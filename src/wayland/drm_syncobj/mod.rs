//! DRM syncobj protocol
//!
//! This module implement the `linux-drm-syncobj-v1` protocol, used to support
//! explicit sync.
//!
//! Currently, the implementation here assumes acquire fences are already signalled
//! when the surface transaction is ready. Use [`DrmSyncPointBlocker`].
//!
//! The server should only expose the protocol if [`supports_syncobj_eventfd`] returns
//! `true`. Or it won't be possible to create the blocker. This is similar to other
//! implementations.
//!
//! The release fence is signaled when all references to a
//! [`Buffer`][crate::backend::renderer::utils::Buffer] are dropped. If any asynchronous
//! GPU release fences were attached to the [`Buffer`][crate::backend::renderer::utils::Buffer]
//! (e.g. via [`Frame::track_buffer`][crate::backend::renderer::Frame::track_buffer] or
//! [`Buffer::add_release_fence`][crate::backend::renderer::utils::Buffer::add_release_fence]),
//! the merged fence is transferred into the release timeline point instead of signaling immediately.
//!
//! ```no_run
//! # use smithay::wayland::drm_syncobj::*;
//!
//! pub struct State {
//!     syncobj_state: Option<DrmSyncobjState>,
//! }
//!
//! impl DrmSyncobjHandler for State {
//!     fn drm_syncobj_state(&mut self) -> Option<&mut DrmSyncobjState> {
//!         self.syncobj_state.as_mut()
//!     }
//! }
//!
//! # let mut display = wayland_server::Display::<State>::new().unwrap();
//! # let display_handle = display.handle();
//! # let import_device = todo!();
//! let syncobj_state = if supports_syncobj_eventfd(&import_device) {
//!     Some(DrmSyncobjState::new::<State>(&display_handle, import_device))
//! } else {
//!     None
//! };
//!
//! smithay::delegate_dispatch2!(State);
//! ```

use std::{
    cell::RefCell,
    os::unix::io::AsFd,
    sync::{Arc, Weak},
};
use tracing::warn;
use wayland_protocols::wp::linux_drm_syncobj::v1::server::{
    wp_linux_drm_syncobj_manager_v1::{self, WpLinuxDrmSyncobjManagerV1},
    wp_linux_drm_syncobj_surface_v1::{self, WpLinuxDrmSyncobjSurfaceV1},
    wp_linux_drm_syncobj_timeline_v1::{self, WpLinuxDrmSyncobjTimelineV1},
};
use wayland_server::{
    Client, DataInit, Dispatch, DisplayHandle, GlobalDispatch, New, Resource, Weak as WlWeak,
    backend::GlobalId, protocol::wl_surface::WlSurface,
};

use super::{
    compositor::{self, BufferAssignment, Cacheable, SurfaceAttributes, with_states},
    dmabuf::get_dmabuf,
};
use crate::{
    backend::drm::DrmDeviceFd,
    wayland::{Dispatch2, GlobalData, GlobalDispatch2},
};

mod sync_point;
pub use sync_point::*;

/// Test if DRM device supports `syncobj_eventfd`.
// Similar to test used in Mutter
pub fn supports_syncobj_eventfd(device: &DrmDeviceFd) -> bool {
    // Pass device as placeholder for eventfd as well, since `drm_ffi` requires
    // a valid fd.
    match drm_ffi::syncobj::eventfd(device.as_fd(), 0, 0, device.as_fd(), false) {
        Ok(_) => unreachable!(),
        Err(err) => err.kind() == std::io::ErrorKind::NotFound,
    }
}

/// Handler trait for DRM syncobj protocol.
pub trait DrmSyncobjHandler {
    /// Returns a mutable reference to the [`DrmSyncobjState`] delegate type
    fn drm_syncobj_state(&mut self) -> Option<&mut DrmSyncobjState>;
}

/// Data associated with a drm syncobj global
#[allow(missing_debug_implementations)]
pub struct DrmSyncobjGlobalData {
    filter: Box<dyn for<'c> Fn(&'c Client) -> bool + Send + Sync>,
}

fn signal_release_point(release_point: Option<DrmSyncPoint>) {
    if let Some(release_point) = release_point {
        if let Err(err) = release_point.signal() {
            tracing::error!("Failed to signal syncobj release point: {}", err);
        }
    }
}

/// Pending DRM syncobj sync point state
#[derive(Debug, Default)]
pub struct DrmSyncobjCachedState {
    /// Timeline point signaled when buffer is ready to read
    pub acquire_point: Option<DrmSyncPoint>,
    /// Timeline point to be signaled when server is done with buffer
    pub release_point: Option<DrmSyncPoint>,
    /// Whether the commit included a `wl_surface.attach` (new buffer or null).
    buffer_assigned: bool,
    /// Whether this state has been committed (as opposed to uncommitted `pending` state).
    committed: bool,
}

impl Drop for DrmSyncobjCachedState {
    fn drop(&mut self) {
        if self.committed {
            signal_release_point(self.release_point.take());
        }
    }
}

impl Cacheable for DrmSyncobjCachedState {
    fn commit(&mut self, _dh: &DisplayHandle) -> Self {
        Self {
            acquire_point: self.acquire_point.take(),
            release_point: self.release_point.take(),
            buffer_assigned: std::mem::take(&mut self.buffer_assigned),
            committed: true,
        }
    }

    fn merge_into(mut self, into: &mut Self, _dh: &DisplayHandle) {
        if self.buffer_assigned || self.acquire_point.is_some() || self.release_point.is_some() {
            signal_release_point(into.release_point.take());
            into.acquire_point = self.acquire_point.take();
            into.release_point = self.release_point.take();
            into.buffer_assigned = true;
            into.committed = true;
        }
    }
}

/// Delegate type for a `wp_linux_drm_syncobj_manager_v1` global
#[derive(Debug)]
pub struct DrmSyncobjState {
    global: GlobalId,
    import_device: Option<DrmDeviceFd>,
    known_timelines: Vec<Weak<DrmTimelineInner>>,
}

impl DrmSyncobjState {
    /// Create a new `wp_linux_drm_syncobj_manager_v1` global
    ///
    /// The `import_device` will be used to import the syncobj fds, and wait on them.
    pub fn new<D>(display: &DisplayHandle, import_device: DrmDeviceFd) -> Self
    where
        D: GlobalDispatch<WpLinuxDrmSyncobjManagerV1, DrmSyncobjGlobalData>,
        D: 'static,
    {
        Self::new_with_filter::<D, _>(display, import_device, |_| true)
    }

    /// Create a new `wp_linuxdrm_syncobj_manager_v1` global with a client filter
    ///
    /// The `import_device` will be used to import the syncobj fds, and wait on them.
    pub fn new_with_filter<D, F>(display: &DisplayHandle, import_device: DrmDeviceFd, filter: F) -> Self
    where
        D: GlobalDispatch<WpLinuxDrmSyncobjManagerV1, DrmSyncobjGlobalData>,
        D: 'static,
        F: for<'c> Fn(&'c Client) -> bool + Send + Sync + 'static,
    {
        let global = display.create_global::<D, WpLinuxDrmSyncobjManagerV1, DrmSyncobjGlobalData>(
            1,
            DrmSyncobjGlobalData {
                filter: Box::new(filter),
            },
        );

        Self {
            global,
            import_device: Some(import_device),
            known_timelines: Vec::new(),
        }
    }

    /// Closes the current `import_device`, allowing compositors to acquire a new fd.
    pub fn close_device<'a>(&'a mut self) -> CloseGuard<'a> {
        self.import_device.take();
        CloseGuard { state: self }
    }

    /// Sets a new `import_device` to import the syncobj fds and wait on them.
    pub fn update_device(&mut self, import_device: DrmDeviceFd) {
        self.known_timelines.retain(|weak| {
            let Some(timeline) = weak.upgrade() else {
                return false;
            };
            if let Err(err) = timeline.update_device(&import_device) {
                warn!(?err, "Failed to update existing timeline");
            }
            true
        });
        self.import_device = Some(import_device);
    }

    /// Destroys the state and returns the `GlobalId` for compositors to disable/destroy.
    ///
    /// Note: This will cause any future timeline import to raise a protocol error for
    /// clients that have bound this protocol until [`DrmSyncobjHandler::drm_syncobj_state`] returns `Some` again.
    pub fn into_global(self) -> GlobalId {
        for timeline in self.known_timelines.iter().filter_map(Weak::upgrade) {
            timeline.invalidate();
        }
        self.global
    }
}

/// Guard returned by [`DrmSyncobjState::close_device`] to allow temporarily closing the import device.
#[derive(Debug)]
#[must_use = "You need to assign a new import device to not break the drm_syncobj global."]
pub struct CloseGuard<'a> {
    state: &'a mut DrmSyncobjState,
}

impl<'a> CloseGuard<'a> {
    /// Sets a new `import_device` to import the syncobj fds and wait on them.
    pub fn update_device(self, import_device: DrmDeviceFd) {
        self.state.update_device(import_device);
    }
}

impl<D> GlobalDispatch2<WpLinuxDrmSyncobjManagerV1, D> for DrmSyncobjGlobalData
where
    D: Dispatch<WpLinuxDrmSyncobjManagerV1, GlobalData>,
{
    fn bind(
        &self,
        _state: &mut D,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<WpLinuxDrmSyncobjManagerV1>,
        data_init: &mut DataInit<'_, D>,
    ) {
        data_init.init::<_, _>(resource, GlobalData);
    }

    fn can_view(&self, client: &Client) -> bool {
        (self.filter)(client)
    }
}

fn commit_hook<D: DrmSyncobjHandler>(_data: &mut D, _dh: &DisplayHandle, surface: &WlSurface) {
    compositor::with_states(surface, |states| {
        let (has_buffer_assignment, new_buffer_is_dmabuf) = {
            let mut attrs_cached = states.cached_state.get::<SurfaceAttributes>();
            match attrs_cached.pending().buffer.as_ref() {
                Some(BufferAssignment::NewBuffer(buffer)) => (true, Some(get_dmabuf(buffer).is_ok())),
                Some(BufferAssignment::Removed) => (true, None),
                None => (false, None),
            }
        };

        let mut cached = states.cached_state.get::<DrmSyncobjCachedState>();
        let pending = cached.pending();
        pending.buffer_assigned = has_buffer_assignment;

        if let Some(data) = states
            .data_map
            .get::<RefCell<Option<WpLinuxDrmSyncobjSurfaceV1>>>()
        {
            if let Some(syncobj_surface) = data.borrow().as_ref() {
                match (
                    new_buffer_is_dmabuf,
                    &pending.acquire_point,
                    &pending.release_point,
                ) {
                    (None, None, None) => {}
                    (None, Some(_), _) | (None, _, Some(_)) => {
                        syncobj_surface.post_error(
                            wp_linux_drm_syncobj_surface_v1::Error::NoBuffer,
                            "sync point without buffer",
                        );
                    }
                    (Some(_), None, _) => {
                        syncobj_surface.post_error(
                            wp_linux_drm_syncobj_surface_v1::Error::NoAcquirePoint,
                            "buffer without acquire point",
                        );
                    }
                    (Some(_), Some(_), None) => {
                        syncobj_surface.post_error(
                            wp_linux_drm_syncobj_surface_v1::Error::NoReleasePoint,
                            "buffer without release point",
                        );
                    }
                    (Some(is_dmabuf), Some(acquire), Some(release)) => {
                        if acquire.timeline == release.timeline && release.point <= acquire.point {
                            syncobj_surface.post_error(
                                wp_linux_drm_syncobj_surface_v1::Error::ConflictingPoints,
                                format!(
                                    "release point {} is not greater than acquire point {}",
                                    release.point, acquire.point
                                ),
                            );
                        } else if !is_dmabuf {
                            syncobj_surface.post_error(
                                wp_linux_drm_syncobj_surface_v1::Error::UnsupportedBuffer,
                                "sync points with non-dmabuf buffer",
                            );
                        }
                    }
                }
            }
        }
    });
}

fn destruction_hook<D: DrmSyncobjHandler>(_data: &mut D, surface: &WlSurface) {
    compositor::with_states(surface, |states| {
        let mut cached = states.cached_state.get::<DrmSyncobjCachedState>();
        // Discard uncommitted pending points without signaling.
        cached.pending().acquire_point = None;
        cached.pending().release_point = None;
        // Dropping each drained cached state signals its committed `release_point` via `Drop`.
        for _ in cached.drain_cache() {}
        cached.current().acquire_point = None;
        signal_release_point(cached.current().release_point.take());
    });
}

impl<D> Dispatch2<WpLinuxDrmSyncobjManagerV1, D> for GlobalData
where
    D: Dispatch<WpLinuxDrmSyncobjSurfaceV1, DrmSyncobjSurfaceData>,
    D: Dispatch<WpLinuxDrmSyncobjTimelineV1, DrmSyncobjTimelineData>,
    D: DrmSyncobjHandler,
{
    fn request(
        &self,
        state: &mut D,
        _client: &Client,
        resource: &WpLinuxDrmSyncobjManagerV1,
        request: wp_linux_drm_syncobj_manager_v1::Request,
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, D>,
    ) {
        match request {
            wp_linux_drm_syncobj_manager_v1::Request::GetSurface { id, surface } => {
                let already_exists = with_states(&surface, |states| {
                    states
                        .data_map
                        .get::<RefCell<Option<WpLinuxDrmSyncobjSurfaceV1>>>()
                        .map(|v| v.borrow().is_some())
                        .unwrap_or(false)
                });
                if already_exists {
                    resource.post_error(
                        wp_linux_drm_syncobj_manager_v1::Error::SurfaceExists,
                        "the surface already has a syncobj_surface object associated",
                    );
                    return;
                }
                let syncobj_surface = data_init.init::<_, _>(
                    id,
                    DrmSyncobjSurfaceData {
                        surface: surface.downgrade(),
                    },
                );
                let first_attach = with_states(&surface, |states| {
                    let inserted = states
                        .data_map
                        .insert_if_missing(|| RefCell::new(None::<WpLinuxDrmSyncobjSurfaceV1>));
                    *states
                        .data_map
                        .get::<RefCell<Option<WpLinuxDrmSyncobjSurfaceV1>>>()
                        .unwrap()
                        .borrow_mut() = Some(syncobj_surface);
                    inserted
                });
                if first_attach {
                    compositor::add_pre_commit_hook::<D, _>(&surface, commit_hook);
                    compositor::add_destruction_hook::<D, _>(&surface, destruction_hook);
                }
            }
            wp_linux_drm_syncobj_manager_v1::Request::ImportTimeline { id, fd } => {
                if let Some(state) = state.drm_syncobj_state() {
                    match state.import_device.as_ref().map(|dev| DrmTimeline::new(dev, fd)) {
                        Some(Ok(timeline)) => {
                            state.known_timelines.retain(|t| t.strong_count() > 0);
                            state.known_timelines.push(Arc::downgrade(&timeline.0));
                            data_init.init::<_, _>(id, DrmSyncobjTimelineData { timeline });
                        }
                        Some(Err(err)) => {
                            resource.post_error(
                                wp_linux_drm_syncobj_manager_v1::Error::InvalidTimeline,
                                format!("failed to import syncobj timeline: {err}"),
                            );
                        }
                        None => {
                            resource.post_error(
                                wp_linux_drm_syncobj_manager_v1::Error::InvalidTimeline,
                                "failed to import syncobj timeline: No device",
                            );
                        }
                    }
                } else {
                    resource.post_error(
                        wp_linux_drm_syncobj_manager_v1::Error::InvalidTimeline,
                        "global orphaned",
                    )
                }
            }
            wp_linux_drm_syncobj_manager_v1::Request::Destroy => {}
            _ => unreachable!(),
        }
    }
}

/// Data attached to wp_linux_drm_syncobj_surface_v1 objects
#[derive(Debug)]
pub struct DrmSyncobjSurfaceData {
    surface: WlWeak<WlSurface>,
}

impl<D> Dispatch2<WpLinuxDrmSyncobjSurfaceV1, D> for DrmSyncobjSurfaceData
where
    D: DrmSyncobjHandler,
{
    fn request(
        &self,
        _state: &mut D,
        _client: &Client,
        resource: &WpLinuxDrmSyncobjSurfaceV1,
        request: wp_linux_drm_syncobj_surface_v1::Request,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, D>,
    ) {
        match request {
            wp_linux_drm_syncobj_surface_v1::Request::Destroy => {
                if let Ok(surface) = self.surface.upgrade() {
                    with_states(&surface, |states| {
                        *states
                            .data_map
                            .get::<RefCell<Option<WpLinuxDrmSyncobjSurfaceV1>>>()
                            .unwrap()
                            .borrow_mut() = None;
                        // Committed sync points should still be used, while uncommitted
                        // pending points are discarded without signaling.
                        let mut cached = states.cached_state.get::<DrmSyncobjCachedState>();
                        cached.pending().acquire_point = None;
                        cached.pending().release_point = None;
                    });
                }
            }
            wp_linux_drm_syncobj_surface_v1::Request::SetAcquirePoint {
                timeline,
                point_hi,
                point_lo,
            } => {
                let Ok(surface) = self.surface.upgrade() else {
                    resource.post_error(
                        wp_linux_drm_syncobj_surface_v1::Error::NoSurface,
                        "Set acquire point for destroyed surface.",
                    );
                    return;
                };

                let sync_point = DrmSyncPoint {
                    timeline: timeline
                        .data::<DrmSyncobjTimelineData>()
                        .unwrap()
                        .timeline
                        .clone(),
                    point: ((point_hi as u64) << 32) + (point_lo as u64),
                };
                with_states(&surface, |states| {
                    let mut cached = states.cached_state.get::<DrmSyncobjCachedState>();
                    let cached_state = cached.pending();
                    cached_state.acquire_point = Some(sync_point);
                });
            }
            wp_linux_drm_syncobj_surface_v1::Request::SetReleasePoint {
                timeline,
                point_hi,
                point_lo,
            } => {
                let Ok(surface) = self.surface.upgrade() else {
                    resource.post_error(
                        wp_linux_drm_syncobj_surface_v1::Error::NoSurface,
                        "Set release point for destroyed surface.",
                    );
                    return;
                };

                let sync_point = DrmSyncPoint {
                    timeline: timeline
                        .data::<DrmSyncobjTimelineData>()
                        .unwrap()
                        .timeline
                        .clone(),
                    point: ((point_hi as u64) << 32) + (point_lo as u64),
                };
                with_states(&surface, |states| {
                    let mut cached = states.cached_state.get::<DrmSyncobjCachedState>();
                    let cached_state = cached.pending();
                    cached_state.release_point = Some(sync_point);
                });
            }
            _ => unreachable!(),
        }
    }
}

/// Data attached to wp_linux_drm_syncobj_timeline_v1 objects
#[derive(Debug)]
pub struct DrmSyncobjTimelineData {
    timeline: DrmTimeline,
}

impl<D: DrmSyncobjHandler> Dispatch2<WpLinuxDrmSyncobjTimelineV1, D> for DrmSyncobjTimelineData {
    fn request(
        &self,
        _state: &mut D,
        _client: &Client,
        _resource: &WpLinuxDrmSyncobjTimelineV1,
        request: wp_linux_drm_syncobj_timeline_v1::Request,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, D>,
    ) {
        match request {
            wp_linux_drm_syncobj_timeline_v1::Request::Destroy => {}
            _ => unreachable!(),
        }
    }

    fn destroyed(
        &self,
        state: &mut D,
        _client: wayland_server::backend::ClientId,
        _resource: &WpLinuxDrmSyncobjTimelineV1,
    ) {
        if let Some(state) = state.drm_syncobj_state() {
            let this = Arc::downgrade(&self.timeline.0);
            state.known_timelines.retain(|t| {
                // Keep timelines still referenced by committed `DrmSyncPoint`s even after
                // the protocol resource is destroyed so `update_device` / `invalidate`
                // continue to reach them. `self.timeline` is dropped right after this
                // callback, so it requires at least 2 strong refs to remain tracked.
                let min_count = usize::from(Weak::ptr_eq(t, &this)) + 1;
                t.strong_count() >= min_count
            });
        }
    }
}
