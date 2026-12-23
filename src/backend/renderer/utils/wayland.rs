#[cfg(feature = "backend_drm")]
use crate::backend::renderer::sync::SyncPoint;
#[cfg(feature = "backend_drm")]
use crate::wayland::drm_syncobj::{
    DrmSyncPoint, DrmSyncobjCachedState, is_sync_file_signaled, merge_sync_files, wait_sync_file,
};
use crate::{
    backend::renderer::{
        ContextId, ErasedContextId, ImportAll, Renderer, Texture, buffer_dimensions, buffer_has_alpha,
        element::RenderElement,
    },
    utils::{Buffer as BufferCoord, Coordinate, Logical, Physical, Point, Rectangle, Scale, Size, Transform},
    wayland::{
        compositor::{
            self, BufferAssignment, Damage, RectangleKind, SUBSURFACE_ROLE, SubsurfaceCachedState,
            SurfaceAttributes, SurfaceData, TraversalAction, add_destruction_hook, is_sync_subsurface,
            with_surface_tree_downward, with_surface_tree_upward,
        },
        viewporter,
    },
};

#[cfg(feature = "backend_drm")]
use std::os::unix::io::{AsFd, BorrowedFd, OwnedFd};
#[cfg(feature = "backend_drm")]
use std::sync::atomic::{AtomicBool, Ordering};
use std::{
    any::Any,
    collections::{HashMap, hash_map::Entry},
    sync::{Arc, Mutex},
};

use super::{CommitCounter, DamageBag, DamageSet, DamageSnapshot, SurfaceView};
use tracing::{error, instrument, warn};
use wayland_server::protocol::{wl_buffer::WlBuffer, wl_surface::WlSurface};

/// Type stored in WlSurface states data_map
///
/// ```rs
/// compositor::with_states(surface, |states| {
///     let data = states.data_map.get::<RendererSurfaceStateUserData>();
/// });
/// ```
pub type RendererSurfaceStateUserData = Mutex<RendererSurfaceState>;

/// Surface state for rendering related data
#[derive(Default, Debug)]
pub struct RendererSurfaceState {
    pub(crate) buffer_dimensions: Option<Size<i32, BufferCoord>>,
    pub(crate) buffer_scale: i32,
    pub(crate) buffer_transform: Transform,
    pub(crate) buffer_has_alpha: Option<bool>,
    pub(crate) buffer: Option<Buffer>,
    pub(crate) damage: DamageBag<i32, BufferCoord>,
    pub(crate) renderer_seen: HashMap<ErasedContextId, CommitCounter>,
    pub(crate) textures: HashMap<ErasedContextId, Box<dyn Any>>,
    pub(crate) surface_view: Option<SurfaceView>,
    pub(crate) opaque_regions: Vec<Rectangle<i32, Logical>>,
}

/// SAFETY: Only thing unsafe here is the `Box<dyn Any>`, which are the textures.
/// Those are guarded by our Renderers handling thread-safety and the `ContextId`.
/// Theoretically a renderer could be thread-safe, but its texture type isn't, but that is **very** theoretical.
unsafe impl Send for RendererSurfaceState {}
unsafe impl Sync for RendererSurfaceState {}

#[derive(Debug)]
struct WlBufferGuard(WlBuffer);

impl Drop for WlBufferGuard {
    #[inline]
    fn drop(&mut self) {
        self.0.release();
    }
}

#[cfg(feature = "backend_drm")]
#[derive(Debug)]
struct ExplicitSync {
    acquire_point: DrmSyncPoint,
    acquire_signaled: AtomicBool,
    release_point: DrmSyncPoint,
    release_fence: Mutex<Option<OwnedFd>>,
}

#[cfg(feature = "backend_drm")]
impl ExplicitSync {
    fn new(acquire_point: DrmSyncPoint, release_point: DrmSyncPoint) -> Self {
        let acquire_signaled = AtomicBool::new(acquire_point.is_signaled());
        Self {
            acquire_point,
            acquire_signaled,
            release_point,
            release_fence: Mutex::new(None),
        }
    }
}

#[cfg(feature = "backend_drm")]
impl Drop for ExplicitSync {
    fn drop(&mut self) {
        let sync_file = self
            .release_fence
            .get_mut()
            .unwrap_or_else(|err| err.into_inner())
            .take();
        if let Some(sync_file) = sync_file {
            if !is_sync_file_signaled(sync_file.as_fd()) {
                match self.release_point.import_sync_file(sync_file.as_fd()) {
                    Ok(()) => return,
                    Err(err) => {
                        warn!(
                            ?err,
                            "Failed to import release sync file into syncobj timeline, waiting before signaling"
                        );
                        wait_sync_file(sync_file.as_fd());
                    }
                }
            }
        }
        if let Err(err) = self.release_point.signal() {
            error!("Failed to signal syncobj release point: {}", err);
        }
    }
}

/// A wayland buffer
#[derive(Debug, Clone)]
pub struct Buffer {
    buffer: Arc<WlBufferGuard>,
    #[cfg(feature = "backend_drm")]
    sync: Option<Arc<ExplicitSync>>,
}

impl Buffer {
    /// Create a buffer with implicit sync
    pub fn with_implicit(buffer: WlBuffer) -> Self {
        Self {
            buffer: Arc::new(WlBufferGuard(buffer)),
            #[cfg(feature = "backend_drm")]
            sync: None,
        }
    }

    /// Create a buffer with explicit acquire and release sync points
    #[cfg(feature = "backend_drm")]
    pub fn with_explicit(buffer: WlBuffer, acquire_point: DrmSyncPoint, release_point: DrmSyncPoint) -> Self {
        Self {
            buffer: Arc::new(WlBufferGuard(buffer)),
            sync: Some(Arc::new(ExplicitSync::new(acquire_point, release_point))),
        }
    }

    #[cfg(feature = "backend_drm")]
    #[allow(dead_code)]
    pub(crate) fn acquire_point(&self) -> Option<&DrmSyncPoint> {
        self.sync.as_ref().map(|sync| &sync.acquire_point)
    }

    /// Returns the explicit acquire point if it has not yet been observed as signaled.
    ///
    /// Once signaled (e.g. already waited on by `DrmSyncPointBlocker`), subsequent calls
    /// return `None` via a cached atomic load with zero ioctls.
    #[cfg(feature = "backend_drm")]
    #[allow(dead_code)]
    pub(crate) fn pending_acquire_point(&self) -> Option<&DrmSyncPoint> {
        let sync = self.sync.as_ref()?;
        if sync.acquire_signaled.load(Ordering::Acquire) {
            return None;
        }
        if sync.acquire_point.is_signaled() {
            sync.acquire_signaled.store(true, Ordering::Release);
            return None;
        }
        Some(&sync.acquire_point)
    }

    /// Returns the explicit synchronization release point associated with this buffer, if any.
    #[cfg(feature = "backend_drm")]
    pub fn release_point(&self) -> Option<&DrmSyncPoint> {
        self.sync.as_ref().map(|sync| &sync.release_point)
    }

    #[cfg(feature = "backend_drm")]
    #[inline]
    pub(crate) fn has_explicit_release(&self) -> bool {
        self.sync.is_some()
    }

    #[cfg(feature = "backend_drm")]
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.buffer, &other.buffer)
            && match (&self.sync, &other.sync) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            }
    }

    /// Attach a DRM `sync_file` fence fd that must signal before this buffer's
    /// explicit synchronization release point is signaled.
    ///
    /// Multiple fences are merged via `SYNC_IOC_MERGE` so all concurrent GPU
    /// accesses complete before the client's release timeline point signals.
    ///
    /// If this buffer has no explicit release point, this is a no-op.
    #[cfg(feature = "backend_drm")]
    pub fn add_release_fence(&self, fd: BorrowedFd<'_>) {
        let Some(sync) = &self.sync else {
            return;
        };
        let mut fence = sync.release_fence.lock().unwrap_or_else(|err| err.into_inner());
        let res = match fence.as_ref() {
            Some(existing) => merge_sync_files(existing.as_fd(), fd),
            None => fd.try_clone_to_owned(),
        };
        match res {
            Ok(merged) => *fence = Some(merged),
            Err(err) => {
                drop(fence);
                warn!(
                    ?err,
                    "Failed to attach release sync file, waiting on fence before release"
                );
                wait_sync_file(fd);
            }
        }
    }

    /// Attach a renderer completion [`SyncPoint`] that must be reached before this
    /// buffer's explicit synchronization release point is signaled.
    ///
    /// If `sync` can be exported as a native `sync_file` fd, it is merged into the
    /// buffer's release fence and transferred asynchronously into the DRM syncobj
    /// timeline when the buffer is dropped. Otherwise, the fence is waited on
    /// synchronously.
    ///
    /// If this buffer has no explicit release point or `sync` is already reached,
    /// this is a no-op.
    #[cfg(feature = "backend_drm")]
    pub fn add_release_sync(&self, sync: &SyncPoint) {
        if self.sync.is_none() || sync.is_reached() {
            return;
        }
        if let Some(fd) = sync.export() {
            self.add_release_fence(fd.as_fd());
        } else {
            let _ = sync.wait();
        }
    }
}

impl std::ops::Deref for Buffer {
    type Target = WlBuffer;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.buffer.0
    }
}

impl PartialEq<WlBuffer> for Buffer {
    #[inline]
    fn eq(&self, other: &WlBuffer) -> bool {
        self.buffer.0 == *other
    }
}

impl PartialEq<WlBuffer> for &Buffer {
    #[inline]
    fn eq(&self, other: &WlBuffer) -> bool {
        self.buffer.0 == *other
    }
}

impl RendererSurfaceState {
    #[profiling::function]
    pub(crate) fn update_buffer(&mut self, states: &SurfaceData) {
        #[cfg(feature = "backend_drm")]
        let mut guard = states.cached_state.get::<DrmSyncobjCachedState>();
        #[cfg(feature = "backend_drm")]
        let syncobj_state = guard.current();

        let mut guard = states.cached_state.get::<SurfaceAttributes>();
        let attrs = guard.current();

        let new_buffer = matches!(attrs.buffer, Some(BufferAssignment::NewBuffer(_)));
        match attrs.buffer.take() {
            Some(BufferAssignment::NewBuffer(buffer)) => {
                #[cfg(feature = "backend_drm")]
                let sync_points = (
                    syncobj_state.acquire_point.take(),
                    syncobj_state.release_point.take(),
                );

                self.buffer_dimensions = buffer_dimensions(&buffer);
                if self.buffer_dimensions.is_none() {
                    // This results in us rendering nothing (can happen e.g. for failed egl-buffer-calls),
                    // but it is better than crashing the compositor for a bad buffer
                    #[cfg(feature = "backend_drm")]
                    if let Some(release_point) = sync_points.1 {
                        if let Err(err) = release_point.signal() {
                            error!("Failed to signal syncobj release point: {}", err);
                        }
                    }
                    self.reset();
                    return;
                }
                self.buffer_has_alpha = buffer_has_alpha(&buffer);
                self.buffer_scale = attrs.buffer_scale;
                self.buffer_transform = attrs.buffer_transform.into();

                #[cfg(feature = "backend_drm")]
                let sync = match sync_points {
                    (Some(acquire_point), Some(release_point)) => {
                        Some(Arc::new(ExplicitSync::new(acquire_point, release_point)))
                    }
                    (None, Some(release_point)) => {
                        if let Err(err) = release_point.signal() {
                            error!("Failed to signal syncobj release point: {}", err);
                        }
                        None
                    }
                    _ => None,
                };

                match &mut self.buffer {
                    Some(existing) if *existing == buffer => {
                        #[cfg(feature = "backend_drm")]
                        {
                            existing.sync = sync;
                        }
                    }
                    slot => {
                        *slot = Some(Buffer {
                            buffer: Arc::new(WlBufferGuard(buffer)),
                            #[cfg(feature = "backend_drm")]
                            sync,
                        });
                    }
                }

                self.textures.clear();
            }
            Some(BufferAssignment::Removed) => {
                #[cfg(feature = "backend_drm")]
                {
                    syncobj_state.acquire_point = None;
                    if let Some(release_point) = syncobj_state.release_point.take() {
                        if let Err(err) = release_point.signal() {
                            error!("Failed to signal syncobj release point: {}", err);
                        }
                    }
                }
                self.reset();
                return;
            }
            None => {}
        };

        let Some(buffer_dimensions) = self.buffer_dimensions else {
            // nothing to be done without a buffer
            return;
        };

        let surface_size = buffer_dimensions.to_logical(self.buffer_scale, self.buffer_transform);
        let surface_view = SurfaceView::from_states(states, surface_size, attrs.client_scale);
        let surface_view_changed = self.surface_view.replace(surface_view) != Some(surface_view);

        // if we received a new buffer also process the attached damage
        if new_buffer {
            let buffer_damage = attrs.damage.drain(..).flat_map(|dmg| {
                match dmg {
                    Damage::Buffer(rect) => rect,
                    Damage::Surface(rect) => surface_view.rect_to_local(rect).to_i32_up().to_buffer(
                        self.buffer_scale,
                        self.buffer_transform,
                        &surface_size,
                    ),
                }
                .intersection(Rectangle::from_size(buffer_dimensions))
            });
            self.damage.add(buffer_damage);
        }

        // if the buffer or our view changed rebuild our opaque regions
        if new_buffer || surface_view_changed {
            self.opaque_regions.clear();
            if !self.buffer_has_alpha.unwrap_or(true) {
                self.opaque_regions.push(Rectangle::from_size(surface_view.dst))
            } else if let Some(region_attributes) = &attrs.opaque_region {
                let opaque_regions = region_attributes
                    .rects
                    .iter()
                    .map(|(kind, rect)| {
                        let dest_size = surface_view.dst;

                        let rect_constrained_loc = rect.loc.constrain(Rectangle::from_size(dest_size));
                        let rect_clamped_size = rect
                            .size
                            .clamp((0, 0), (dest_size.to_point() - rect_constrained_loc).to_size());

                        let rect = Rectangle::new(rect_constrained_loc, rect_clamped_size);

                        (kind, rect)
                    })
                    .fold(
                        std::mem::take(&mut self.opaque_regions),
                        |mut new_regions, (kind, rect)| {
                            match kind {
                                RectangleKind::Add => {
                                    let added_regions = rect.subtract_rects(
                                        new_regions
                                            .iter()
                                            .filter(|region| region.overlaps_or_touches(rect))
                                            .copied(),
                                    );
                                    new_regions.extend(added_regions);
                                }
                                RectangleKind::Subtract => {
                                    new_regions =
                                        Rectangle::subtract_rects_many_in_place(new_regions, [rect]);
                                }
                            }

                            new_regions
                        },
                    );

                self.opaque_regions = opaque_regions;
            }
        }
    }

    /// Get the current commit position of this surface
    ///
    /// The position should be saved after calling [`damage_since`](RendererSurfaceState::damage_since) and
    /// provided as the commit in the next call.
    pub fn current_commit(&self) -> CommitCounter {
        self.damage.current_commit()
    }

    /// Gets the damage since the last commit
    ///
    /// If either the commit is `None` or the commit is too old
    /// the whole buffer will be returned as damage.
    pub fn damage_since(&self, commit: Option<CommitCounter>) -> DamageSet<i32, BufferCoord> {
        self.damage.damage_since(commit).unwrap_or_else(|| {
            self.buffer_dimensions
                .as_ref()
                .map(|size| DamageSet::from_slice(&[Rectangle::from_size(*size)]))
                .unwrap_or_default()
        })
    }

    /// Gets the current damage of this surface
    pub fn damage(&self) -> DamageSnapshot<i32, BufferCoord> {
        self.damage.snapshot()
    }

    /// Returns the logical size of the current attached buffer
    pub fn buffer_size(&self) -> Option<Size<i32, Logical>> {
        self.buffer_dimensions
            .as_ref()
            .map(|dim| dim.to_logical(self.buffer_scale, self.buffer_transform))
    }

    /// Returns the scale of the current attached buffer
    pub fn buffer_scale(&self) -> i32 {
        self.buffer_scale
    }

    /// Returns the transform of the current attached buffer
    pub fn buffer_transform(&self) -> Transform {
        self.buffer_transform
    }

    /// Returns the logical size of the surface.
    ///
    /// Note: The surface size may not be equal to the buffer size in case
    /// a viewport has been attached to the surface.
    pub fn surface_size(&self) -> Option<Size<i32, Logical>> {
        self.surface_view.map(|view| view.dst)
    }

    /// Get the attached buffer.
    /// Can be used to check if surface is mapped
    pub fn buffer(&self) -> Option<&Buffer> {
        self.buffer.as_ref()
    }

    /// Gets a reference to the texture for the specified renderer context
    pub fn texture<T>(&self, id: ContextId<T>) -> Option<&T>
    where
        T: Texture + 'static,
    {
        self.textures.get(&id.erased()).and_then(|e| e.downcast_ref())
    }

    /// Gets the opaque regions of this surface
    pub fn opaque_regions(&self) -> Option<&[Rectangle<i32, Logical>]> {
        // If the surface is unmapped there can be no opaque regions
        self.surface_size()?;

        // To make it easier for upstream, but to no re-allocate a
        // new vec if the opaque regions change for return None
        // on empty regions
        if self.opaque_regions.is_empty() {
            return None;
        }

        Some(&self.opaque_regions[..])
    }

    /// Gets the [`SurfaceView`] of this surface
    pub fn view(&self) -> Option<SurfaceView> {
        self.surface_view
    }

    fn reset(&mut self) {
        self.buffer_dimensions = None;
        self.buffer = None;
        self.textures.clear();
        self.damage.reset();
        self.surface_view = None;
        self.buffer_has_alpha = None;
        self.opaque_regions.clear();
    }
}

/// Handler to let smithay take over buffer management.
///
/// Needs to be called first on the commit-callback of
/// [`crate::wayland::compositor::CompositorHandler::commit`].
///
/// Consumes the buffer of [`SurfaceAttributes`], the buffer will
/// not be accessible anymore, but [`draw_render_elements`] and other
/// `draw_*` helpers of the [desktop module](`crate::desktop`) will
/// become usable for surfaces handled this way.
#[profiling::function]
pub fn on_commit_buffer_handler<D: 'static>(surface: &WlSurface) {
    if !is_sync_subsurface(surface) {
        let mut new_surfaces = Vec::new();
        with_surface_tree_upward(
            surface,
            (),
            |_, _, _| TraversalAction::DoChildren(()),
            |surf, states, _| {
                if states
                    .data_map
                    .insert_if_missing_threadsafe(|| Mutex::new(RendererSurfaceState::default()))
                {
                    new_surfaces.push(surf.clone());
                }
                let mut data = states
                    .data_map
                    .get::<RendererSurfaceStateUserData>()
                    .unwrap()
                    .lock()
                    .unwrap();
                data.update_buffer(states);
            },
            |_, _, _| true,
        );
        for surf in &new_surfaces {
            add_destruction_hook(surf, |_: &mut D, surface| {
                // We reset the state on destruction before the user_data is dropped
                // to prevent a deadlock which can happen if we try to send a buffer
                // release during drop. This also enables us to free resources earlier
                // like the stored textures
                compositor::with_states(surface, |data| {
                    if let Some(mut state) = data
                        .data_map
                        .get::<RendererSurfaceStateUserData>()
                        .map(|s| s.lock().unwrap())
                    {
                        state.reset();
                    }
                    #[cfg(feature = "renderer_multi")]
                    crate::backend::renderer::multigpu::clear_surface_textures(data);
                });
            });
        }
    }
}

impl SurfaceView {
    fn from_states(states: &SurfaceData, surface_size: Size<i32, Logical>, client_scale: f64) -> SurfaceView {
        viewporter::ensure_viewport_valid(states, surface_size);
        let mut viewport_state = states.cached_state.get::<viewporter::ViewportCachedState>();
        let viewport = viewport_state.current();

        let src = viewport
            .src
            .unwrap_or_else(|| Rectangle::from_size(surface_size.to_f64()));
        let dst = viewport.size().unwrap_or(
            surface_size
                .to_f64()
                .to_client(1.)
                .to_logical(client_scale)
                .to_i32_round(),
        );
        let offset = if states.role == Some(SUBSURFACE_ROLE) {
            states
                .cached_state
                .get::<SubsurfaceCachedState>()
                .current()
                .location
        } else {
            Default::default()
        };
        SurfaceView { src, dst, offset }
    }

    pub(crate) fn rect_to_global<N>(&self, rect: Rectangle<N, Logical>) -> Rectangle<f64, Logical>
    where
        N: Coordinate,
    {
        let scale = self.scale();
        let mut rect = rect.to_f64();
        rect.loc -= self.src.loc;
        rect.upscale(scale)
    }

    pub(crate) fn rect_to_local<N>(&self, rect: Rectangle<N, Logical>) -> Rectangle<f64, Logical>
    where
        N: Coordinate,
    {
        let scale = self.scale();
        let mut rect = rect.to_f64().downscale(scale);
        rect.loc += self.src.loc;
        rect
    }

    fn scale(&self) -> Scale<f64> {
        Scale::from((
            self.dst.w as f64 / self.src.size.w,
            self.dst.h as f64 / self.src.size.h,
        ))
    }
}

/// Access the buffer related states associated to this surface
///
/// Calls [`compositor::with_states`] internally.
///
/// Returns `None`, if there never was a commit processed through `on_commit_buffer_handler`.
pub fn with_renderer_surface_state<F, T>(surface: &WlSurface, cb: F) -> Option<T>
where
    F: FnOnce(&mut RendererSurfaceState) -> T,
{
    compositor::with_states(surface, |states| {
        let data = states.data_map.get::<RendererSurfaceStateUserData>()?;
        Some(cb(&mut data.lock().unwrap()))
    })
}

/// Imports buffers of a surface using a given [`Renderer`]
///
/// This (or `import_surface_tree`) need to be called before`draw_render_elements`, if used later.
///
/// Note: This will do nothing, if you are not using
/// [`crate::backend::renderer::utils::on_commit_buffer_handler`]
/// to let smithay handle buffer management.
#[instrument(level = "trace", skip_all)]
#[profiling::function]
pub fn import_surface<R>(renderer: &mut R, states: &SurfaceData) -> Result<(), R::Error>
where
    R: Renderer + ImportAll,
    R::TextureId: 'static,
{
    if let Some(data_mutex) = states.data_map.get::<RendererSurfaceStateUserData>() {
        let context_id = renderer.context_id().erased();
        let (buffer, buffer_damage) = {
            let data = data_mutex.lock().unwrap();
            if data.textures.contains_key(&context_id) {
                return Ok(());
            }
            let Some(buffer) = data.buffer.clone() else {
                return Ok(());
            };
            // There is no point in importing a single pixel buffer
            if matches!(
                crate::backend::renderer::buffer_type(&buffer),
                Some(crate::backend::renderer::BufferType::SinglePixel)
            ) {
                return Ok(());
            }
            let last_commit = data.renderer_seen.get(&context_id);
            let buffer_damage = data.damage_since(last_commit.copied());
            (buffer, buffer_damage)
        };

        match renderer.import_buffer(&buffer, Some(states), &buffer_damage) {
            Some(Ok(m)) => {
                #[cfg(all(feature = "renderer_multi", feature = "backend_drm"))]
                if buffer.has_explicit_release()
                    && let Some(multi_tex) =
                        (&m as &dyn Any).downcast_ref::<crate::backend::renderer::multigpu::MultiTexture>()
                    && let Some(sync) = multi_tex.import_sync(&context_id)
                {
                    buffer.add_release_sync(&sync);
                }
                let mut data = data_mutex.lock().unwrap();
                if data
                    .buffer
                    .as_ref()
                    .is_some_and(|current| Arc::ptr_eq(&current.buffer, &buffer.buffer))
                    && let Entry::Vacant(e) = data.textures.entry(context_id.clone())
                {
                    e.insert(Box::new(m));
                    let commit = data.current_commit();
                    data.renderer_seen.insert(context_id, commit);
                }
            }
            Some(Err(err)) => {
                warn!("Error loading buffer: {}", err);
                return Err(err);
            }
            None => {
                error!("Unknown buffer format for: {:?}", buffer);
            }
        }
    }

    Ok(())
}

/// Imports buffers of a surface and its subsurfaces using a given [`Renderer`].
///
/// This (or `import_surface`) need to be called before `draw_render_elements`, if used later.
///
/// Note: This will do nothing, if you are not using
/// [`crate::backend::renderer::utils::on_commit_buffer_handler`]
/// to let smithay handle buffer management.
#[instrument(level = "trace", skip_all)]
#[profiling::function]
pub fn import_surface_tree<R>(renderer: &mut R, surface: &WlSurface) -> Result<(), R::Error>
where
    R: Renderer + ImportAll,
    R::TextureId: 'static,
{
    let scale = 1.0;
    let location: Point<f64, Physical> = (0.0, 0.0).into();

    let mut result = Ok(());
    with_surface_tree_downward(
        surface,
        location,
        |_surface, states, location| {
            let mut location = *location;
            // Import a new buffer if necessary
            if let Err(err) = import_surface(renderer, states) {
                result = Err(err);
            }

            if let Some(data) = states.data_map.get::<RendererSurfaceStateUserData>() {
                let mut data_ref = data.lock().unwrap();
                let data = &mut *data_ref;
                // Now, should we be drawn ?
                if data.textures.contains_key(&renderer.context_id().erased()) {
                    // if yes, also process the children
                    let surface_view = data.surface_view.unwrap();
                    location += surface_view.offset.to_f64().to_physical(scale);
                    TraversalAction::DoChildren(location)
                } else {
                    // we are not displayed, so our children are neither
                    TraversalAction::SkipChildren
                }
            } else {
                // we are not displayed, so our children are neither
                TraversalAction::SkipChildren
            }
        },
        |_, _, _| {},
        |_, _, _| true,
    );
    result
}

/// Draws the render elements using a given [`Renderer`] and [`Frame`](crate::backend::renderer::Frame)
///
/// - `scale` needs to be equivalent to the fractional scale the rendered result should have.
/// - `location` is the position the surface should be drawn at.
/// - `damage` is the set of regions that should be drawn relative to the same origin as the location.
///
/// Note: This element will render nothing, if you are not using
/// [`crate::backend::renderer::utils::on_commit_buffer_handler`]
/// to let smithay handle buffer management.
#[instrument(level = "trace", skip(frame, scale, elements))]
#[profiling::function]
pub fn draw_render_elements<R, S, E>(
    frame: &mut R::Frame<'_, '_>,
    scale: S,
    elements: &[E],
    damage: &[Rectangle<i32, Physical>],
) -> Result<Option<Vec<Rectangle<i32, Physical>>>, R::Error>
where
    R: Renderer,
    R::TextureId: 'static,
    S: Into<Scale<f64>>,
    E: RenderElement<R>,
{
    let scale = scale.into();

    let mut render_elements: Vec<&E> = Vec::with_capacity(elements.len());
    let mut opaque_regions: Vec<Rectangle<i32, Physical>> = Vec::new();
    let mut render_damage: Vec<Rectangle<i32, Physical>> = Vec::with_capacity(damage.len());

    for element in elements {
        let element_geometry = element.geometry(scale);

        // Then test if the element is completely hidden behind opaque regions
        let is_hidden = element_geometry
            .subtract_rects(opaque_regions.iter().copied())
            .is_empty();

        if is_hidden {
            // No need to draw a completely hidden element
            continue;
        }

        render_damage.extend(Rectangle::subtract_rects_many(
            damage.iter().copied(),
            opaque_regions.iter().copied(),
        ));

        opaque_regions.extend(element.opaque_regions(scale).into_iter().map(|mut region| {
            region.loc += element_geometry.loc;
            region
        }));
        render_elements.insert(0, element);
    }

    // Optimize the damage for rendering
    render_damage.dedup();
    render_damage.retain(|rect| !rect.is_empty());
    // filter damage outside of the output gep and merge overlapping rectangles
    render_damage = render_damage
        .into_iter()
        .fold(Vec::new(), |new_damage, mut rect| {
            // replace with drain_filter, when that becomes stable to reuse the original Vec's memory
            let (overlapping, mut new_damage): (Vec<_>, Vec<_>) = new_damage
                .into_iter()
                .partition(|other| other.overlaps_or_touches(rect));

            for overlap in overlapping {
                rect = rect.merge(overlap);
            }
            new_damage.push(rect);
            new_damage
        });

    if render_damage.is_empty() {
        return Ok(None);
    }

    for element in render_elements.iter() {
        let element_geometry = element.geometry(scale);

        let element_damage = damage
            .iter()
            .filter_map(|d| d.intersection(element_geometry))
            .map(|mut d| {
                d.loc -= element_geometry.loc;
                d
            })
            .collect::<Vec<_>>();

        if element_damage.is_empty() {
            continue;
        }

        element.draw(frame, element.src(), element_geometry, &element_damage, &[], None)?;
    }

    Ok(Some(render_damage))
}
