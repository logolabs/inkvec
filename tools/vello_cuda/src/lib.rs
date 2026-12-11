mod cuda_ffi;
mod dlpack;

use ash::khr::{external_memory_fd, external_semaphore_fd};
use ash::vk;
use cuda_ffi::{CudaApi, CudaExternalMemory, CudaExternalSemaphore, CudaStream};
use kurbo::{Affine, Rect};
use peniko::{Brush, Color, Fill};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::collections::HashMap;
use std::ffi::c_void;
use vello::{AaConfig, AaSupport, RenderParams, Renderer, RendererOptions, Scene};

const NUM_SLOTS: usize = 2;

struct CachedSvg {
    width: f64,
    height: f64,
    full_scene: Scene,
    op_mask_scenes: Vec<Scene>,
    op_color_scenes: Vec<Scene>,
}

struct ExtSlot {
    vk_buffer: vk::Buffer,
    vk_memory: vk::DeviceMemory,
    vk_render_done_sem: vk::Semaphore,
    vk_cuda_done_sem: vk::Semaphore,
    cmd_pool: vk::CommandPool,
    cmd_buf: vk::CommandBuffer,
    fence: vk::Fence,
    cuda_ext_mem: CudaExternalMemory,
    cuda_ptr: *mut c_void,
    cuda_render_done_sem: CudaExternalSemaphore,
    cuda_cuda_done_sem: CudaExternalSemaphore,
    used: bool,
}

fn letterbox_affine(svg_w: f64, svg_h: f64, tile_w: u32, tile_h: u32) -> Affine {
    let sw = svg_w.max(1.0);
    let sh = svg_h.max(1.0);
    let tw = tile_w as f64;
    let th = tile_h as f64;
    let scale = (tw / sw).min(th / sh);
    let pad_x = (tw - sw * scale) * 0.5;
    let pad_y = (th - sh * scale) * 0.5;
    Affine::translate((pad_x, pad_y)) * Affine::scale(scale)
}

fn build_tile_affine(
    tile_x: f64,
    tile_y: f64,
    svg_w: f64,
    svg_h: f64,
    tile_w: u32,
    tile_h: u32,
    extra_affine: Option<[f64; 6]>,
) -> Affine {
    let lbox = letterbox_affine(svg_w, svg_h, tile_w, tile_h);
    let local = match extra_affine {
        Some(a) => Affine::new(a) * lbox,
        None => lbox,
    };
    Affine::translate((tile_x, tile_y)) * local
}

fn extract_op_scenes_from_group(
    group: &usvg::Group,
    op_masks: &mut Vec<Scene>,
    op_colors: &mut Vec<Scene>,
) {
    let white_brush = Brush::Solid(Color::WHITE);
    for node in group.children() {
        match node {
            usvg::Node::Group(g) => {
                extract_op_scenes_from_group(g, op_masks, op_colors);
            }
            usvg::Node::Path(path) => {
                if !path.is_visible() {
                    continue;
                }
                let local_path = vello_svg::util::to_bez_path(path);
                let transform = vello_svg::util::to_affine(&path.abs_transform());
                let mut mask_scene = Scene::new();
                let mut color_scene = Scene::new();

                let draw_fill = |ms: &mut Scene, cs: &mut Scene| {
                    if let Some(fill) = path.fill() {
                        let rule = match fill.rule() {
                            usvg::FillRule::NonZero => Fill::NonZero,
                            usvg::FillRule::EvenOdd => Fill::EvenOdd,
                        };
                        ms.fill(rule, transform, &white_brush, None, &local_path);
                        if let Some((brush, brush_xf)) =
                            vello_svg::util::to_brush(fill.paint(), fill.opacity())
                        {
                            cs.fill(rule, transform, &brush, Some(brush_xf), &local_path);
                        }
                    }
                };
                let draw_stroke = |ms: &mut Scene, cs: &mut Scene| {
                    if let Some(stroke) = path.stroke() {
                        let conv_stroke = vello_svg::util::to_stroke(stroke);
                        ms.stroke(&conv_stroke, transform, &white_brush, None, &local_path);
                        if let Some((brush, brush_xf)) =
                            vello_svg::util::to_brush(stroke.paint(), stroke.opacity())
                        {
                            cs.stroke(&conv_stroke, transform, &brush, Some(brush_xf), &local_path);
                        }
                    }
                };

                match path.paint_order() {
                    usvg::PaintOrder::FillAndStroke => {
                        draw_fill(&mut mask_scene, &mut color_scene);
                        draw_stroke(&mut mask_scene, &mut color_scene);
                    }
                    usvg::PaintOrder::StrokeAndFill => {
                        draw_stroke(&mut mask_scene, &mut color_scene);
                        draw_fill(&mut mask_scene, &mut color_scene);
                    }
                }
                op_masks.push(mask_scene);
                op_colors.push(color_scene);
            }
            _ => {}
        }
    }
}

fn compile_svg_internal(svg_str: &str) -> Result<CachedSvg, String> {
    let opts = usvg::Options::default();
    let tree = usvg::Tree::from_str(svg_str, &opts).map_err(|e| format!("usvg parse error: {e}"))?;
    let sz = tree.size();
    let mut full_scene = Scene::new();
    vello_svg::append_tree_with(&mut full_scene, &tree, &mut |_scene, _node| {});
    let mut op_mask_scenes = Vec::new();
    let mut op_color_scenes = Vec::new();
    extract_op_scenes_from_group(tree.root(), &mut op_mask_scenes, &mut op_color_scenes);
    Ok(CachedSvg {
        width: sz.width() as f64,
        height: sz.height() as f64,
        full_scene,
        op_mask_scenes,
        op_color_scenes,
    })
}

fn find_memory_type(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    type_filter: u32,
    required_flags: vk::MemoryPropertyFlags,
) -> Option<u32> {
    for i in 0..mem_props.memory_type_count {
        let idx = i as usize;
        if (type_filter & (1 << i)) != 0
            && mem_props.memory_types[idx]
                .property_flags
                .contains(required_flags)
        {
            return Some(i);
        }
    }
    None
}

#[pyclass(unsendable)]
pub struct VelloCudaRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    renderer: Renderer,
    raw_device: ash::Device,
    raw_queue: vk::Queue,
    max_buffer_bytes: usize,
    cuda_device_id: i32,
    cuda_api: &'static CudaApi,
    slots: Vec<ExtSlot>,
    frame_counter: usize,
    texture_cache: HashMap<(u32, u32), Vec<(wgpu::Texture, wgpu::TextureView)>>,
    cached_svgs: Vec<CachedSvg>,
}

impl VelloCudaRenderer {
    fn get_or_create_textures(&mut self, grid_w: u32, grid_h: u32) -> &[(wgpu::Texture, wgpu::TextureView)] {
        if !self.texture_cache.contains_key(&(grid_w, grid_h)) {
            let mut slot_textures = Vec::with_capacity(NUM_SLOTS);
            for s in 0..NUM_SLOTS {
                let tex = self.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(&format!("vello_grid_{grid_w}x{grid_h}_{s}")),
                    size: wgpu::Extent3d {
                        width: grid_w,
                        height: grid_h,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                });
                let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
                slot_textures.push((tex, view));
            }
            self.texture_cache.insert((grid_w, grid_h), slot_textures);
        }
        self.texture_cache.get(&(grid_w, grid_h)).unwrap()
    }

    fn render_scene_to_slot(
        &mut self,
        scene: &Scene,
        grid_w: u32,
        grid_h: u32,
    ) -> Result<(usize, usize), String> {
        let nbytes = (grid_w as usize) * (grid_h as usize) * 4;
        if nbytes > self.max_buffer_bytes {
            return Err(format!(
                "Grid {grid_w}x{grid_h} requires {nbytes} bytes > max_buffer_bytes={}",
                self.max_buffer_bytes
            ));
        }

        let slot_idx = self.frame_counter % NUM_SLOTS;
        self.frame_counter += 1;

        self.get_or_create_textures(grid_w, grid_h);

        let _ = self.device.poll(wgpu::PollType::Poll);

        // Wait on slot fence before resetting command buffer & overwriting wgpu texture slot
        let (fence, cmd_pool, cmd_buf, vk_buffer, vk_render_done_sem, vk_cuda_done_sem, was_used) = {
            let slot = &self.slots[slot_idx];
            (
                slot.fence,
                slot.cmd_pool,
                slot.cmd_buf,
                slot.vk_buffer,
                slot.vk_render_done_sem,
                slot.vk_cuda_done_sem,
                slot.used,
            )
        };

        unsafe {
            if was_used {
                self.raw_device
                    .wait_for_fences(&[fence], true, u64::MAX)
                    .map_err(|e| format!("vkWaitForFences failed: {e:?}"))?;
            }
            self.raw_device
                .reset_fences(&[fence])
                .map_err(|e| format!("vkResetFences failed: {e:?}"))?;
        }

        let view_ref = &self.texture_cache.get(&(grid_w, grid_h)).unwrap()[slot_idx].1;
        let params = RenderParams {
            base_color: Color::BLACK,
            width: grid_w,
            height: grid_h,
            antialiasing_method: AaConfig::Area,
        };
        self.renderer
            .render_to_texture(&self.device, &self.queue, scene, view_ref, &params)
            .map_err(|e| format!("vello render_to_texture error: {e:?}"))?;

        let tex_ref = &self.texture_cache.get(&(grid_w, grid_h)).unwrap()[slot_idx].0;
        let vk_image = unsafe {
            let hal_tex = tex_ref
                .as_hal::<wgpu_hal::vulkan::Api>()
                .ok_or_else(|| "wgpu texture did not expose Vulkan HAL".to_string())?;
            hal_tex.raw_handle()
        };

        unsafe {
            self.raw_device
                .reset_command_pool(cmd_pool, vk::CommandPoolResetFlags::empty())
                .map_err(|e| format!("vkResetCommandPool failed: {e:?}"))?;
            let begin_info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.raw_device
                .begin_command_buffer(cmd_buf, &begin_info)
                .map_err(|e| format!("vkBeginCommandBuffer failed: {e:?}"))?;

            let subresource_range = vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .base_mip_level(0)
                .level_count(1)
                .base_array_layer(0)
                .layer_count(1);

            let barrier_to_src = vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(vk_image)
                .subresource_range(subresource_range);

            self.raw_device.cmd_pipeline_barrier(
                cmd_buf,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier_to_src],
            );

            let region = vk::BufferImageCopy::default()
                .buffer_offset(0)
                .buffer_row_length(0)
                .buffer_image_height(0)
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .mip_level(0)
                        .base_array_layer(0)
                        .layer_count(1),
                )
                .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                .image_extent(vk::Extent3D {
                    width: grid_w,
                    height: grid_h,
                    depth: 1,
                });

            self.raw_device.cmd_copy_image_to_buffer(
                cmd_buf,
                vk_image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk_buffer,
                &[region],
            );

            let barrier_back = vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                .dst_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::SHADER_READ)
                .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(vk_image)
                .subresource_range(subresource_range);

            self.raw_device.cmd_pipeline_barrier(
                cmd_buf,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier_back],
            );

            self.raw_device
                .end_command_buffer(cmd_buf)
                .map_err(|e| format!("vkEndCommandBuffer failed: {e:?}"))?;

            let wait_sems = [vk_cuda_done_sem];
            let wait_stages = [vk::PipelineStageFlags::TRANSFER];
            let signal_sems = [vk_render_done_sem];
            let cbs = [cmd_buf];

            let mut submit_info = vk::SubmitInfo::default()
                .command_buffers(&cbs)
                .signal_semaphores(&signal_sems);
            if was_used {
                submit_info = submit_info
                    .wait_semaphores(&wait_sems)
                    .wait_dst_stage_mask(&wait_stages);
            }

            self.raw_device
                .queue_submit(self.raw_queue, &[submit_info], fence)
                .map_err(|e| format!("vkQueueSubmit failed: {e:?}"))?;
        }

        self.slots[slot_idx].used = true;
        Ok((slot_idx, nbytes))
    }

    fn copy_slot_to_cuda_ptr(
        &self,
        slot_idx: usize,
        dst_ptr: *mut c_void,
        nbytes: usize,
        cuda_stream: CudaStream,
    ) -> Result<(), String> {
        let slot = &self.slots[slot_idx];
        unsafe {
            self.cuda_api
                .wait_external_semaphore(slot.cuda_render_done_sem, cuda_stream)?;
            self.cuda_api
                .memcpy_d2d_async(dst_ptr, slot.cuda_ptr, nbytes, cuda_stream)?;
            self.cuda_api
                .signal_external_semaphore(slot.cuda_cuda_done_sem, cuda_stream)?;
        }
        Ok(())
    }

    fn export_slot_dlpack(
        &self,
        py: Python<'_>,
        slot_idx: usize,
        grid_h: u32,
        grid_w: u32,
        nbytes: usize,
        cuda_stream: CudaStream,
    ) -> PyResult<PyObject> {
        let slot = &self.slots[slot_idx];
        unsafe {
            self.cuda_api
                .wait_external_semaphore(slot.cuda_render_done_sem, cuda_stream)
                .map_err(PyRuntimeError::new_err)?;

            let (out_ptr, free_fn) = self
                .cuda_api
                .alloc_device_async(nbytes, cuda_stream)
                .map_err(PyRuntimeError::new_err)?;

            if let Err(e) =
                self.cuda_api
                    .memcpy_d2d_async(out_ptr, slot.cuda_ptr, nbytes, cuda_stream)
            {
                self.cuda_api.free_device_now(out_ptr);
                return Err(PyRuntimeError::new_err(e));
            }

            if let Err(e) = self
                .cuda_api
                .signal_external_semaphore(slot.cuda_cuda_done_sem, cuda_stream)
            {
                self.cuda_api.free_device_now(out_ptr);
                return Err(PyRuntimeError::new_err(e));
            }

            dlpack::wrap_cuda_u8_hwc_dlpack(
                py,
                out_ptr,
                grid_h as usize,
                grid_w as usize,
                4,
                self.cuda_device_id,
                free_fn,
            )
        }
    }
}

#[pymethods]
impl VelloCudaRenderer {
    #[new]
    #[pyo3(signature = (max_buffer_bytes=67108864, target_uuid=None, cuda_device_id=0))]
    fn new(
        max_buffer_bytes: usize,
        target_uuid: Option<Vec<u8>>,
        cuda_device_id: i32,
    ) -> PyResult<Self> {
        let cuda_api = cuda_ffi::api().map_err(PyRuntimeError::new_err)?;
        cuda_api
            .set_device(cuda_device_id)
            .map_err(PyRuntimeError::new_err)?;

        let mut inst_desc = wgpu::InstanceDescriptor::new_without_display_handle();
        inst_desc.backends = wgpu::Backends::VULKAN;
        inst_desc.flags = wgpu::InstanceFlags::empty();
        let instance = wgpu::Instance::new(inst_desc);

        let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN));
        if adapters.is_empty() {
            return Err(PyRuntimeError::new_err(
                "No Vulkan adapters found. Ensure libvulkan.so.1 and nvidia_icd.aarch64.json are present.",
            ));
        }

        let mut selected_adapter = None;
        for adp in adapters {
            if let Some(ref want_uuid) = target_uuid {
                if want_uuid.len() == 16 {
                    let matched = unsafe {
                        if let Some(hal_adp) = adp.as_hal::<wgpu_hal::vulkan::Api>() {
                            let raw_inst = hal_adp.shared_instance().raw_instance();
                            let raw_phd = hal_adp.raw_physical_device();
                            let mut id_props = vk::PhysicalDeviceIDProperties::default();
                            let mut props2 =
                                vk::PhysicalDeviceProperties2::default().push_next(&mut id_props);
                            raw_inst.get_physical_device_properties2(raw_phd, &mut props2);
                            id_props.device_uuid.as_slice() == want_uuid.as_slice()
                        } else {
                            false
                        }
                    };
                    if matched {
                        selected_adapter = Some(adp);
                        break;
                    }
                }
            } else {
                selected_adapter = Some(adp);
                break;
            }
        }
        let adapter = selected_adapter.ok_or_else(|| {
            PyRuntimeError::new_err("Could not find Vulkan adapter matching target CUDA UUID")
        })?;

        let features = adapter.features()
            & (wgpu::Features::CLEAR_TEXTURE | wgpu::Features::PIPELINE_CACHE);
        let limits = adapter.limits();

        let (raw_instance, raw_phd, raw_device, raw_queue, q_family, device, queue) = unsafe {
            let open_dev = {
                let hal_adp = adapter
                    .as_hal::<wgpu_hal::vulkan::Api>()
                    .ok_or_else(|| PyRuntimeError::new_err("Adapter is not Vulkan HAL"))?;
                let raw_inst = hal_adp.shared_instance().raw_instance().clone();
                let raw_phd = hal_adp.raw_physical_device();

                let open_res = hal_adp
                    .open_with_callback(
                        features,
                        &limits,
                        &wgpu::MemoryHints::Performance,
                        Some(Box::new(|args| {
                            args.extensions.push(ash::khr::external_memory_fd::NAME);
                            args.extensions.push(ash::khr::external_semaphore_fd::NAME);
                        })),
                    )
                    .map_err(|e| PyRuntimeError::new_err(format!("HAL open_with_callback: {e:?}")))?;
                (raw_inst, raw_phd, open_res)
            };
            let (raw_inst, raw_phd, open_res) = open_dev;
            let raw_dev = open_res.device.raw_device().clone();
            let raw_q = open_res.device.raw_queue();
            let props = raw_inst.get_physical_device_queue_family_properties(raw_phd);
            let q_fam = props
                .iter()
                .position(|p| p.queue_flags.contains(vk::QueueFlags::COMPUTE))
                .unwrap_or(0) as u32;

            let (dev, q) = adapter
                .create_device_from_hal(
                    open_res,
                    &wgpu::DeviceDescriptor {
                        label: Some("vello_cuda_device"),
                        required_features: features,
                        required_limits: limits.clone(),
                        experimental_features: wgpu::ExperimentalFeatures::disabled(),
                        memory_hints: wgpu::MemoryHints::Performance,
                        trace: wgpu::Trace::Off,
                    },
                )
                .map_err(|e| PyRuntimeError::new_err(format!("create_device_from_hal: {e:?}")))?;
            (raw_inst, raw_phd, raw_dev, raw_q, q_fam, dev, q)
        };

        let renderer = Renderer::new(
            &device,
            RendererOptions {
                use_cpu: false,
                antialiasing_support: AaSupport::area_only(),
                num_init_threads: None,
                pipeline_cache: None,
            },
        )
        .map_err(|e| PyRuntimeError::new_err(format!("vello Renderer::new failed: {e:?}")))?;

        let ext_mem_fn = external_memory_fd::Device::new(&raw_instance, &raw_device);
        let ext_sem_fn = external_semaphore_fd::Device::new(&raw_instance, &raw_device);
        let mem_props = unsafe { raw_instance.get_physical_device_memory_properties(raw_phd) };

        let mut slots = Vec::with_capacity(NUM_SLOTS);
        for _ in 0..NUM_SLOTS {
            unsafe {
                let mut ext_buf_info = vk::ExternalMemoryBufferCreateInfo::default()
                    .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
                let buf_info = vk::BufferCreateInfo::default()
                    .size(max_buffer_bytes as u64)
                    .usage(vk::BufferUsageFlags::TRANSFER_DST)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .push_next(&mut ext_buf_info);
                let vk_buffer = raw_device
                    .create_buffer(&buf_info, None)
                    .map_err(|e| PyRuntimeError::new_err(format!("vkCreateBuffer: {e:?}")))?;
                let req = raw_device.get_buffer_memory_requirements(vk_buffer);
                let mem_type_idx = find_memory_type(
                    &mem_props,
                    req.memory_type_bits,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                )
                .ok_or_else(|| {
                    PyRuntimeError::new_err("No DEVICE_LOCAL memory type for external buffer")
                })?;

                let mut export_mem_info = vk::ExportMemoryAllocateInfo::default()
                    .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
                let mut dedicated_info =
                    vk::MemoryDedicatedAllocateInfo::default().buffer(vk_buffer);
                let alloc_info = vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mem_type_idx)
                    .push_next(&mut export_mem_info)
                    .push_next(&mut dedicated_info);
                let vk_memory = raw_device
                    .allocate_memory(&alloc_info, None)
                    .map_err(|e| PyRuntimeError::new_err(format!("vkAllocateMemory: {e:?}")))?;
                raw_device
                    .bind_buffer_memory(vk_buffer, vk_memory, 0)
                    .map_err(|e| PyRuntimeError::new_err(format!("vkBindBufferMemory: {e:?}")))?;

                let mem_fd = ext_mem_fn
                    .get_memory_fd(
                        &vk::MemoryGetFdInfoKHR::default()
                            .memory(vk_memory)
                            .handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD),
                    )
                    .map_err(|e| PyRuntimeError::new_err(format!("get_memory_fd: {e:?}")))?;

                let (cuda_ext_mem, cuda_ptr) = cuda_api
                    .import_external_memory(mem_fd, req.size, max_buffer_bytes as u64, true)
                    .map_err(PyRuntimeError::new_err)?;

                let make_ext_sem = || -> PyResult<(vk::Semaphore, CudaExternalSemaphore)> {
                    let mut exp = vk::ExportSemaphoreCreateInfo::default()
                        .handle_types(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD);
                    let info = vk::SemaphoreCreateInfo::default().push_next(&mut exp);
                    let vk_sem = raw_device
                        .create_semaphore(&info, None)
                        .map_err(|e| PyRuntimeError::new_err(format!("vkCreateSemaphore: {e:?}")))?;
                    let fd = ext_sem_fn
                        .get_semaphore_fd(
                            &vk::SemaphoreGetFdInfoKHR::default()
                                .semaphore(vk_sem)
                                .handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD),
                        )
                        .map_err(|e| PyRuntimeError::new_err(format!("get_semaphore_fd: {e:?}")))?;
                    let cuda_sem = cuda_api
                        .import_external_semaphore(fd)
                        .map_err(PyRuntimeError::new_err)?;
                    Ok((vk_sem, cuda_sem))
                };

                let (vk_render_done_sem, cuda_render_done_sem) = make_ext_sem()?;
                let (vk_cuda_done_sem, cuda_cuda_done_sem) = make_ext_sem()?;

                let pool_info = vk::CommandPoolCreateInfo::default()
                    .queue_family_index(q_family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
                let cmd_pool = raw_device
                    .create_command_pool(&pool_info, None)
                    .map_err(|e| PyRuntimeError::new_err(format!("create_command_pool: {e:?}")))?;
                let alloc_cb = vk::CommandBufferAllocateInfo::default()
                    .command_pool(cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1);
                let cmd_buf = raw_device
                    .allocate_command_buffers(&alloc_cb)
                    .map_err(|e| PyRuntimeError::new_err(format!("allocate_command_buffers: {e:?}")))?[0];
                let fence = raw_device
                    .create_fence(&vk::FenceCreateInfo::default(), None)
                    .map_err(|e| PyRuntimeError::new_err(format!("create_fence: {e:?}")))?;

                slots.push(ExtSlot {
                    vk_buffer,
                    vk_memory,
                    vk_render_done_sem,
                    vk_cuda_done_sem,
                    cmd_pool,
                    cmd_buf,
                    fence,
                    cuda_ext_mem,
                    cuda_ptr,
                    cuda_render_done_sem,
                    cuda_cuda_done_sem,
                    used: false,
                });
            }
        }

        Ok(Self {
            device,
            queue,
            renderer,
            raw_device,
            raw_queue,
            max_buffer_bytes,
            cuda_device_id,
            cuda_api,
            slots,
            frame_counter: 0,
            texture_cache: HashMap::new(),
            cached_svgs: Vec::new(),
        })
    }

    fn adapter_name(&self) -> String {
        format!("VelloCudaRenderer(cuda_device={}, max_bytes={})", self.cuda_device_id, self.max_buffer_bytes)
    }

    fn compile_svg(&mut self, svg_str: &str) -> PyResult<usize> {
        let compiled = compile_svg_internal(svg_str).map_err(PyValueError::new_err)?;
        let id = self.cached_svgs.len();
        self.cached_svgs.push(compiled);
        Ok(id)
    }

    fn compile_svgs_batch(&mut self, svg_strs: Vec<String>) -> PyResult<Vec<usize>> {
        let mut ids = Vec::with_capacity(svg_strs.len());
        for s in svg_strs {
            let compiled = compile_svg_internal(&s).map_err(PyValueError::new_err)?;
            let id = self.cached_svgs.len();
            self.cached_svgs.push(compiled);
            ids.push(id);
        }
        Ok(ids)
    }

    fn svg_op_count(&self, svg_id: usize) -> PyResult<usize> {
        let item = self
            .cached_svgs
            .get(svg_id)
            .ok_or_else(|| PyValueError::new_err(format!("Invalid svg_id={svg_id}")))?;
        Ok(item.op_mask_scenes.len())
    }

    #[pyo3(signature = (svgs, bg_rgbas, tile_w, tile_h, cols, cuda_stream=0))]
    fn render_svgs_dlpack(
        &mut self,
        py: Python<'_>,
        svgs: Vec<String>,
        bg_rgbas: Vec<(u8, u8, u8, u8)>,
        tile_w: u32,
        tile_h: u32,
        cols: u32,
        cuda_stream: u64,
    ) -> PyResult<PyObject> {
        let (slot_idx, grid_w, grid_h, nbytes) =
            self.encode_and_submit_raw_svgs(&svgs, &bg_rgbas, tile_w, tile_h, cols)?;
        self.export_slot_dlpack(
            py,
            slot_idx,
            grid_h,
            grid_w,
            nbytes,
            cuda_stream as usize as CudaStream,
        )
    }

    #[pyo3(signature = (svgs, bg_rgbas, tile_w, tile_h, cols, out_ptr, out_nbytes, cuda_stream=0))]
    fn render_svgs_into(
        &mut self,
        svgs: Vec<String>,
        bg_rgbas: Vec<(u8, u8, u8, u8)>,
        tile_w: u32,
        tile_h: u32,
        cols: u32,
        out_ptr: u64,
        out_nbytes: usize,
        cuda_stream: u64,
    ) -> PyResult<()> {
        let (slot_idx, _gw, _gh, nbytes) =
            self.encode_and_submit_raw_svgs(&svgs, &bg_rgbas, tile_w, tile_h, cols)?;
        if out_nbytes < nbytes {
            return Err(PyValueError::new_err(format!(
                "out_nbytes ({out_nbytes}) < required ({nbytes})"
            )));
        }
        self.copy_slot_to_cuda_ptr(
            slot_idx,
            out_ptr as usize as *mut c_void,
            nbytes,
            cuda_stream as usize as CudaStream,
        )
        .map_err(PyRuntimeError::new_err)
    }

    #[pyo3(signature = (svg_ids, bg_rgbas, tile_w, tile_h, cols, affines=None, peel_counts=None, cuda_stream=0))]
    fn render_cached_rgb_dlpack(
        &mut self,
        py: Python<'_>,
        svg_ids: Vec<usize>,
        bg_rgbas: Vec<(u8, u8, u8, u8)>,
        tile_w: u32,
        tile_h: u32,
        cols: u32,
        affines: Option<Vec<[f64; 6]>>,
        peel_counts: Option<Vec<usize>>,
        cuda_stream: u64,
    ) -> PyResult<PyObject> {
        let (slot_idx, grid_w, grid_h, nbytes) = self.encode_and_submit_cached_rgb(
            &svg_ids,
            &bg_rgbas,
            tile_w,
            tile_h,
            cols,
            affines.as_deref(),
            peel_counts.as_deref(),
        )?;
        self.export_slot_dlpack(
            py,
            slot_idx,
            grid_h,
            grid_w,
            nbytes,
            cuda_stream as usize as CudaStream,
        )
    }

    #[pyo3(signature = (svg_ids, bg_rgbas, tile_w, tile_h, cols, out_ptr, out_nbytes, affines=None, peel_counts=None, cuda_stream=0))]
    fn render_cached_rgb_into(
        &mut self,
        svg_ids: Vec<usize>,
        bg_rgbas: Vec<(u8, u8, u8, u8)>,
        tile_w: u32,
        tile_h: u32,
        cols: u32,
        out_ptr: u64,
        out_nbytes: usize,
        affines: Option<Vec<[f64; 6]>>,
        peel_counts: Option<Vec<usize>>,
        cuda_stream: u64,
    ) -> PyResult<()> {
        let (slot_idx, _gw, _gh, nbytes) = self.encode_and_submit_cached_rgb(
            &svg_ids,
            &bg_rgbas,
            tile_w,
            tile_h,
            cols,
            affines.as_deref(),
            peel_counts.as_deref(),
        )?;
        if out_nbytes < nbytes {
            return Err(PyValueError::new_err(format!(
                "out_nbytes ({out_nbytes}) < required ({nbytes})"
            )));
        }
        self.copy_slot_to_cuda_ptr(
            slot_idx,
            out_ptr as usize as *mut c_void,
            nbytes,
            cuda_stream as usize as CudaStream,
        )
        .map_err(PyRuntimeError::new_err)
    }

    #[pyo3(signature = (op_pairs, tile_w, tile_h, cols, affines=None, cuda_stream=0))]
    fn render_cached_ops_dlpack(
        &mut self,
        py: Python<'_>,
        op_pairs: Vec<(usize, usize)>,
        tile_w: u32,
        tile_h: u32,
        cols: u32,
        affines: Option<Vec<[f64; 6]>>,
        cuda_stream: u64,
    ) -> PyResult<PyObject> {
        let (slot_idx, grid_w, grid_h, nbytes) =
            self.encode_and_submit_cached_ops(&op_pairs, tile_w, tile_h, cols, affines.as_deref())?;
        self.export_slot_dlpack(
            py,
            slot_idx,
            grid_h,
            grid_w,
            nbytes,
            cuda_stream as usize as CudaStream,
        )
    }

    #[pyo3(signature = (op_pairs, tile_w, tile_h, cols, out_ptr, out_nbytes, affines=None, cuda_stream=0))]
    fn render_cached_ops_into(
        &mut self,
        op_pairs: Vec<(usize, usize)>,
        tile_w: u32,
        tile_h: u32,
        cols: u32,
        out_ptr: u64,
        out_nbytes: usize,
        affines: Option<Vec<[f64; 6]>>,
        cuda_stream: u64,
    ) -> PyResult<()> {
        let (slot_idx, _gw, _gh, nbytes) =
            self.encode_and_submit_cached_ops(&op_pairs, tile_w, tile_h, cols, affines.as_deref())?;
        if out_nbytes < nbytes {
            return Err(PyValueError::new_err(format!(
                "out_nbytes ({out_nbytes}) < required ({nbytes})"
            )));
        }
        self.copy_slot_to_cuda_ptr(
            slot_idx,
            out_ptr as usize as *mut c_void,
            nbytes,
            cuda_stream as usize as CudaStream,
        )
        .map_err(PyRuntimeError::new_err)
    }
}

impl VelloCudaRenderer {
    fn encode_and_submit_raw_svgs(
        &mut self,
        svgs: &[String],
        bg_rgbas: &[(u8, u8, u8, u8)],
        tile_w: u32,
        tile_h: u32,
        cols: u32,
    ) -> PyResult<(usize, u32, u32, usize)> {
        if svgs.is_empty() || cols == 0 {
            return Err(PyValueError::new_err("svgs must be non-empty and cols > 0"));
        }
        let n = svgs.len();
        let rows = ((n as u32) + cols - 1) / cols;
        let grid_w = cols * tile_w;
        let grid_h = rows * tile_h;
        let mut scene = Scene::new();
        let opts = usvg::Options::default();

        for (i, svg_str) in svgs.iter().enumerate() {
            let r = (i as u32) / cols;
            let c = (i as u32) % cols;
            let tx = (c * tile_w) as f64;
            let ty = (r * tile_h) as f64;
            let clip_rect = Rect::new(tx, ty, tx + tile_w as f64, ty + tile_h as f64);
            let bg = bg_rgbas.get(i).copied().unwrap_or((255, 255, 255, 255));
            let bg_brush = Brush::Solid(Color::from_rgba8(bg.0, bg.1, bg.2, bg.3));

            scene.push_clip_layer(Fill::NonZero, Affine::IDENTITY, &clip_rect);
            scene.fill(Fill::NonZero, Affine::IDENTITY, &bg_brush, None, &clip_rect);

            if let Ok(tree) = usvg::Tree::from_str(svg_str, &opts) {
                let sz = tree.size();
                let mut sub = Scene::new();
                vello_svg::append_tree_with(&mut sub, &tree, &mut |_s, _n| {});
                let xf = build_tile_affine(
                    tx,
                    ty,
                    sz.width() as f64,
                    sz.height() as f64,
                    tile_w,
                    tile_h,
                    None,
                );
                scene.append(&sub, Some(xf));
            }
            scene.pop_layer();
        }

        let (slot_idx, nbytes) = self
            .render_scene_to_slot(&scene, grid_w, grid_h)
            .map_err(PyRuntimeError::new_err)?;
        Ok((slot_idx, grid_w, grid_h, nbytes))
    }

    fn encode_and_submit_cached_rgb(
        &mut self,
        svg_ids: &[usize],
        bg_rgbas: &[(u8, u8, u8, u8)],
        tile_w: u32,
        tile_h: u32,
        cols: u32,
        affines: Option<&[[f64; 6]]>,
        peel_counts: Option<&[usize]>,
    ) -> PyResult<(usize, u32, u32, usize)> {
        if svg_ids.is_empty() || cols == 0 {
            return Err(PyValueError::new_err("svg_ids must be non-empty and cols > 0"));
        }
        let n = svg_ids.len();
        let rows = ((n as u32) + cols - 1) / cols;
        let grid_w = cols * tile_w;
        let grid_h = rows * tile_h;
        let mut scene = Scene::new();

        for (i, &svg_id) in svg_ids.iter().enumerate() {
            let item = self
                .cached_svgs
                .get(svg_id)
                .ok_or_else(|| PyValueError::new_err(format!("Invalid svg_id={svg_id}")))?;
            let r = (i as u32) / cols;
            let c = (i as u32) % cols;
            let tx = (c * tile_w) as f64;
            let ty = (r * tile_h) as f64;
            let clip_rect = Rect::new(tx, ty, tx + tile_w as f64, ty + tile_h as f64);
            let bg = bg_rgbas.get(i).copied().unwrap_or((255, 255, 255, 255));
            let bg_brush = Brush::Solid(Color::from_rgba8(bg.0, bg.1, bg.2, bg.3));
            let extra = affines.and_then(|a| a.get(i).copied());
            let xf = build_tile_affine(tx, ty, item.width, item.height, tile_w, tile_h, extra);

            scene.push_clip_layer(Fill::NonZero, Affine::IDENTITY, &clip_rect);
            scene.fill(Fill::NonZero, Affine::IDENTITY, &bg_brush, None, &clip_rect);

            match peel_counts.and_then(|pc| pc.get(i).copied()) {
                Some(keep_k) if keep_k < item.op_color_scenes.len() => {
                    for op_sc in &item.op_color_scenes[..keep_k] {
                        scene.append(op_sc, Some(xf));
                    }
                }
                _ => {
                    scene.append(&item.full_scene, Some(xf));
                }
            }
            scene.pop_layer();
        }

        let (slot_idx, nbytes) = self
            .render_scene_to_slot(&scene, grid_w, grid_h)
            .map_err(PyRuntimeError::new_err)?;
        Ok((slot_idx, grid_w, grid_h, nbytes))
    }

    fn encode_and_submit_cached_ops(
        &mut self,
        op_pairs: &[(usize, usize)],
        tile_w: u32,
        tile_h: u32,
        cols: u32,
        affines: Option<&[[f64; 6]]>,
    ) -> PyResult<(usize, u32, u32, usize)> {
        if op_pairs.is_empty() || cols == 0 {
            return Err(PyValueError::new_err("op_pairs must be non-empty and cols > 0"));
        }
        let n = op_pairs.len();
        let rows = ((n as u32) + cols - 1) / cols;
        let grid_w = cols * tile_w;
        let grid_h = rows * tile_h;
        let mut scene = Scene::new();
        let black_brush = Brush::Solid(Color::BLACK);

        for (i, &(svg_id, op_idx)) in op_pairs.iter().enumerate() {
            let item = self
                .cached_svgs
                .get(svg_id)
                .ok_or_else(|| PyValueError::new_err(format!("Invalid svg_id={svg_id}")))?;
            let op_scene = item.op_mask_scenes.get(op_idx).ok_or_else(|| {
                PyValueError::new_err(format!("Invalid op_idx={op_idx} for svg_id={svg_id}"))
            })?;
            let r = (i as u32) / cols;
            let c = (i as u32) % cols;
            let tx = (c * tile_w) as f64;
            let ty = (r * tile_h) as f64;
            let clip_rect = Rect::new(tx, ty, tx + tile_w as f64, ty + tile_h as f64);
            let extra = affines.and_then(|a| a.get(i).copied());
            let xf = build_tile_affine(tx, ty, item.width, item.height, tile_w, tile_h, extra);

            scene.push_clip_layer(Fill::NonZero, Affine::IDENTITY, &clip_rect);
            scene.fill(Fill::NonZero, Affine::IDENTITY, &black_brush, None, &clip_rect);
            scene.append(op_scene, Some(xf));
            scene.pop_layer();
        }

        let (slot_idx, nbytes) = self
            .render_scene_to_slot(&scene, grid_w, grid_h)
            .map_err(PyRuntimeError::new_err)?;
        Ok((slot_idx, grid_w, grid_h, nbytes))
    }
}

impl Drop for VelloCudaRenderer {
    fn drop(&mut self) {
        unsafe {
            let _ = self.raw_device.device_wait_idle();
            self.texture_cache.clear();
            for slot in self.slots.drain(..) {
                self.cuda_api
                    .destroy_external_semaphore(slot.cuda_render_done_sem);
                self.cuda_api
                    .destroy_external_semaphore(slot.cuda_cuda_done_sem);
                self.cuda_api.destroy_external_memory(slot.cuda_ext_mem);
                self.raw_device.destroy_fence(slot.fence, None);
                self.raw_device.destroy_command_pool(slot.cmd_pool, None);
                self.raw_device
                    .destroy_semaphore(slot.vk_render_done_sem, None);
                self.raw_device.destroy_semaphore(slot.vk_cuda_done_sem, None);
                self.raw_device.destroy_buffer(slot.vk_buffer, None);
                self.raw_device.free_memory(slot.vk_memory, None);
            }
        }
    }
}

#[pymodule]
fn vello_cuda(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<VelloCudaRenderer>()?;
    Ok(())
}
