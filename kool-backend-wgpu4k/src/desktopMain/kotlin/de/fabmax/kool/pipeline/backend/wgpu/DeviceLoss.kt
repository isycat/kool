package de.fabmax.kool.pipeline.backend.wgpu

import io.ygdrasil.webgpu.Device
import java.lang.foreign.FunctionDescriptor
import java.lang.foreign.Linker
import java.lang.foreign.MemorySegment
import java.lang.foreign.SymbolLookup
import java.lang.foreign.ValueLayout
import java.lang.invoke.MethodHandle

/**
 * Whether a device is lost, as the patched wgpu library tells it (tools/wgpu-native, survive-lost-device.patch): its
 * driver stopped or started again. The library as wgpu-native publishes it ends the process instead, and never says so.
 */
internal object DeviceLoss {
    private val lost: MethodHandle? = find("wgpuDittoDeviceLost", FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS))
    private val lose: MethodHandle? = find("wgpuDittoDeviceLose", FunctionDescriptor.ofVoid(ValueLayout.ADDRESS))

    private fun find(name: String, descriptor: FunctionDescriptor): MethodHandle? =
        SymbolLookup.loaderLookup().find(name).map { Linker.nativeLinker().downcallHandle(it, descriptor) }.orElse(null)

    // Called with its exact type, so asking after every frame makes no objects.
    fun isLost(device: Device): Boolean = lost?.let { it.invokeExact(device.handler.handler.handler as MemorySegment) as Boolean } == true

    fun lose(device: Device) {
        checkNotNull(lose) { "the wgpu library has no wgpuDittoDeviceLose" }.invokeWithArguments(device.handler.handler.handler)
    }
}

/** Loses the GPU device this draws with, as its driver stopping does: for the tests of what an application does then. */
fun RenderBackendWgpu4k.loseDevice() = DeviceLoss.lose(device as Device)
