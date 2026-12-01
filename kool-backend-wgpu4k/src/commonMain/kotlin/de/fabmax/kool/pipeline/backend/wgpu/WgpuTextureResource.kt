package de.fabmax.kool.pipeline.backend.wgpu

import de.fabmax.kool.pipeline.backend.GpuTexture
import de.fabmax.kool.pipeline.backend.stats.TextureInfo
import de.fabmax.kool.util.BaseReleasable
import io.ygdrasil.webgpu.GPUTexture
import io.ygdrasil.webgpu.GPUTextureDescriptor

class WgpuTextureResource(
    val imageInfo: GPUTextureDescriptor,
    val gpuTexture: GPUTexture
) : BaseReleasable(), GpuTexture {
    override val width: Int get() = gpuTexture.width.toInt()
    override val height: Int get() = gpuTexture.height.toInt()
    override val depth: Int get() = gpuTexture.depthOrArrayLayers.toInt()

    // Every sample of every pixel: a multi-sampled attachment holds sampleCount of them.
    private val textureInfo = TextureInfo(
        texture = null,
        size = (
            gpuTexture.width.toLong() * gpuTexture.height.toLong() * gpuTexture.depthOrArrayLayers.toLong() *
                imageInfo.bytesPerPx * imageInfo.sampleCount.toLong() * imageInfo.mipMapFactor
            ).toLong()
    )

    // Its channels are the letters its name starts with (bgra, rg, r), each as wide as the bits after them; a depth
    // format's one value is as wide as its bits, with a 24-bit depth kept in 4 bytes as drivers keep it.
    private val GPUTextureDescriptor.bytesPerPx: Int get() {
        val name = format.name.lowercase()
        val bits = Regex("[0-9]+").find(name)?.value?.toInt() ?: 32
        val channelBytes = maxOf(1, bits / 8)
        return when {
            name.startsWith("depth") || name.startsWith("stencil") -> if (bits == 24) 4 else channelBytes
            else -> name.takeWhile { it in "rgba" }.length.coerceAtLeast(1) * channelBytes
        }
    }

    private val GPUTextureDescriptor.mipMapFactor: Double get() = if (mipLevelCount > 1u) { 1.333 } else 1.0

    override fun doRelease() {
        gpuTexture.close()
        textureInfo.deleted()
    }
}