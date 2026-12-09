export interface VirtualMeshDevice {
  adapter: GPUAdapter;
  device: GPUDevice;
}

export async function requestVirtualMeshDevice(): Promise<VirtualMeshDevice> {
  if (!navigator.gpu) {
    throw new Error('WebGPU is not available in this browser.');
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) {
    throw new Error('Failed to acquire a WebGPU adapter.');
  }

  const requiredFeatures: GPUFeatureName[] = [];
  if (adapter.features.has('timestamp-query')) {
    requiredFeatures.push('timestamp-query');
  }
  if (adapter.features.has('rg11b10ufloat-renderable')) {
    requiredFeatures.push('rg11b10ufloat-renderable');
  }

  const requiredLimits: Record<string, number> = {
    maxStorageBufferBindingSize: Math.min(
      adapter.limits.maxStorageBufferBindingSize,
      512 * 1024 * 1024
    ),
    maxBufferSize: Math.min(adapter.limits.maxBufferSize, 512 * 1024 * 1024),
  };

  const device = await adapter.requestDevice({
    requiredFeatures,
    requiredLimits,
  });
  return { adapter, device };
}
