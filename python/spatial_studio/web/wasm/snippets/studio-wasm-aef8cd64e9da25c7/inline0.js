
export function waitGpuDone(canvas) {
    return canvas.getContext('webgpu').getConfiguration().device.queue.onSubmittedWorkDone();
}
