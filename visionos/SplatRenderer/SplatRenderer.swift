import Foundation
import Metal
import simd

public struct SplatView {
    public var worldToCamera: simd_float4x4      // OpenCV axes (x right, y down, z forward)
    public var fx: Float, fy: Float, cx: Float, cy: Float
    public var width: Int, height: Int
    public init(worldToCamera: simd_float4x4, fx: Float, fy: Float, cx: Float, cy: Float, width: Int, height: Int) {
        self.worldToCamera = worldToCamera; self.fx = fx; self.fy = fy; self.cx = cx; self.cy = cy; self.width = width; self.height = height
    }
    public var cameraPosition: SIMD3<Float> {
        let r = simd_float3x3(worldToCamera.columns.0.xyz, worldToCamera.columns.1.xyz, worldToCamera.columns.2.xyz)
        return -(r.transpose * worldToCamera.columns.3.xyz)
    }
}
extension SIMD4 where Scalar == Float { var xyz: SIMD3<Float> { SIMD3(x, y, z) } }

struct SplatParams {
    var view: simd_float4x4
    var intr: SIMD4<Float>
    var vp: SIMD4<Float>
    var cnt: SIMD4<UInt32>
    var camPos: SIMD4<Float>
}

public struct RenderTarget { public var texture: MTLTexture; public var slice: Int
    public init(texture: MTLTexture, slice: Int = 0) { self.texture = texture; self.slice = slice } }

public final class SplatRenderer {
    public let device: MTLDevice
    public let colorFormat: MTLPixelFormat
    private let queue: MTLCommandQueue
    private let projectPSO, sortLocalPSO, sortGlobalPSO, sortMergePSO, argsPSO: MTLComputePipelineState
    private let renderPSO: MTLRenderPipelineState
    private var pA: MTLBuffer?, pB: MTLBuffer?, pC: MTLBuffer?, kv: MTLBuffer?
    private let visible: MTLBuffer, args: MTLBuffer
    private var capacity = 0
    public private(set) var lastGPUMilliseconds: Double = 0
    public private(set) var lastVisible: Int = 0
    public var guardBandPixels: Float = 64
    public var maxViews = 2

    public var queueRef: MTLCommandQueue { queue }

    public init(device: MTLDevice, colorFormat: MTLPixelFormat = .rgba16Float, library: MTLLibrary? = nil) throws {
        self.device = device; self.colorFormat = colorFormat
        queue = device.makeCommandQueue()!
        let lib = try library ?? device.makeLibrary(source: splatShaderSource, options: nil)
        func cp(_ n: String) throws -> MTLComputePipelineState { try device.makeComputePipelineState(function: lib.makeFunction(name: n)!) }
        projectPSO = try cp("project_splats"); sortLocalPSO = try cp("bitonic_local_sort"); sortGlobalPSO = try cp("bitonic_global")
        sortMergePSO = try cp("bitonic_local_merge"); argsPSO = try cp("write_args")
        let d = MTLRenderPipelineDescriptor()
        d.vertexFunction = lib.makeFunction(name: "splat_vertex"); d.fragmentFunction = lib.makeFunction(name: "splat_fragment")
        let ca = d.colorAttachments[0]!
        ca.pixelFormat = colorFormat; ca.isBlendingEnabled = true
        ca.sourceRGBBlendFactor = .one; ca.destinationRGBBlendFactor = .oneMinusSourceAlpha
        ca.sourceAlphaBlendFactor = .one; ca.destinationAlphaBlendFactor = .oneMinusSourceAlpha
        renderPSO = try device.makeRenderPipelineState(descriptor: d)
        visible = device.makeBuffer(length: 4, options: .storageModePrivate)!
        args = device.makeBuffer(length: 16, options: .storageModePrivate)!
    }

    static func nextPow2(_ n: Int) -> Int { var p = 1024; while p < n { p <<= 1 }; return p }

    private func ensureCapacity(_ pad: Int, views: Int) {
        guard pad * views > capacity else { return }
        capacity = pad * views
        pA = device.makeBuffer(length: capacity * 16, options: .storageModePrivate); pB = device.makeBuffer(length: capacity * 16, options: .storageModePrivate)
        pC = device.makeBuffer(length: capacity * 16, options: .storageModePrivate); kv = device.makeBuffer(length: pad * 8, options: .storageModePrivate)
    }
    public var gpuBytes: Int { capacity * 48 + (kv?.length ?? 0) }

    /// Encode one frame for `views` (1 = mono, 2 = stereo) into `targets`. Returns the command buffer (not yet committed).
    /// `activeCount` <= set.count is the adaptive point budget; scales are boosted by sqrt(N/active) to preserve coverage.
    @discardableResult
    public func encode(set: GaussianSet, frame: Int, views: [SplatView], targets: [RenderTarget], activeCount: Int,
                       clear: MTLClearColor = MTLClearColorMake(0, 0, 0, 0), onComplete: ((Double) -> Void)? = nil) -> MTLCommandBuffer {
        precondition(views.count == targets.count && views.count <= 4)
        let active = max(1, min(activeCount, set.count)); let pad = Self.nextPow2(active)
        ensureCapacity(pad, views: views.count)
        let cb = queue.makeCommandBuffer()!
        let blit = cb.makeBlitCommandEncoder()!; blit.fill(buffer: visible, range: 0..<4, value: 0); blit.endEncoding()
        let boost = Float(sqrt(Double(set.count) / Double(active)))
        let fOff = (frame % max(1, set.frames)) * set.count * 20
        let ce = cb.makeComputeCommandEncoder()!
        for (e, v) in views.enumerated() {
            var p = SplatParams(view: v.worldToCamera, intr: [v.fx, v.fy, v.cx, v.cy], vp: [Float(v.width), Float(v.height), boost, 0.05],
                                cnt: [UInt32(active), UInt32(pad), UInt32(set.shDegree), e == 0 ? 1 : 0], camPos: SIMD4(v.cameraPosition, guardBandPixels))
            var n = UInt32(set.count)
            ce.setComputePipelineState(projectPSO)
            ce.setBuffer(set.frameBuffer, offset: fOff, index: 0); ce.setBuffer(set.rgbBuffer, offset: 0, index: 1)
            ce.setBuffer(set.opacityBuffer, offset: 0, index: 2); ce.setBuffer(set.shBuffer, offset: 0, index: 3)
            ce.setBuffer(pA, offset: e * pad * 16, index: 4); ce.setBuffer(pB, offset: e * pad * 16, index: 5); ce.setBuffer(pC, offset: e * pad * 16, index: 6)
            ce.setBuffer(kv, offset: 0, index: 7); ce.setBuffer(visible, offset: 0, index: 8)
            ce.setBytes(&p, length: MemoryLayout<SplatParams>.stride, index: 9); ce.setBytes(&n, length: 4, index: 10)
            ce.dispatchThreads(MTLSize(width: pad, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        // bitonic sort on (key,index) pairs, ascending key
        let tg = MTLSize(width: 1024, height: 1, depth: 1), grid = MTLSize(width: pad, height: 1, depth: 1)
        ce.setComputePipelineState(sortLocalPSO); ce.setBuffer(kv, offset: 0, index: 0); ce.dispatchThreads(grid, threadsPerThreadgroup: tg)
        var k = 2048
        while k <= pad {
            var j = k >> 1
            while j >= 1024 {
                var kj = SIMD2<UInt32>(UInt32(k), UInt32(j))
                ce.setComputePipelineState(sortGlobalPSO); ce.setBuffer(kv, offset: 0, index: 0); ce.setBytes(&kj, length: 8, index: 1)
                ce.dispatchThreads(grid, threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)); j >>= 1
            }
            var kk = UInt32(k)
            ce.setComputePipelineState(sortMergePSO); ce.setBuffer(kv, offset: 0, index: 0); ce.setBytes(&kk, length: 4, index: 1)
            ce.dispatchThreads(grid, threadsPerThreadgroup: tg); k <<= 1
        }
        ce.setComputePipelineState(argsPSO); ce.setBuffer(visible, offset: 0, index: 0); ce.setBuffer(args, offset: 0, index: 1)
        ce.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
        ce.endEncoding()
        for (e, v) in views.enumerated() {
            let rp = MTLRenderPassDescriptor()
            rp.colorAttachments[0].texture = targets[e].texture; rp.colorAttachments[0].slice = targets[e].slice
            rp.colorAttachments[0].loadAction = .clear; rp.colorAttachments[0].clearColor = clear; rp.colorAttachments[0].storeAction = .store
            let re = cb.makeRenderCommandEncoder(descriptor: rp)!
            re.setRenderPipelineState(renderPSO)
            var size = SIMD2<Float>(Float(v.width), Float(v.height))
            re.setVertexBuffer(kv, offset: 0, index: 0); re.setVertexBuffer(pA, offset: e * pad * 16, index: 1)
            re.setVertexBuffer(pB, offset: e * pad * 16, index: 2); re.setVertexBuffer(pC, offset: e * pad * 16, index: 3)
            re.setVertexBytes(&size, length: 8, index: 4)
            re.drawPrimitives(type: .triangleStrip, indirectBuffer: args, indirectBufferOffset: 0)
            re.endEncoding()
        }
        cb.addCompletedHandler { [weak self] c in
            if let e = c.error { print("[SplatRenderer] GPU error: \(e)") }
            let ms = (c.gpuEndTime - c.gpuStartTime) * 1000
            self?.lastGPUMilliseconds = ms; onComplete?(ms)
        }
        return cb
    }

    /// Read the visible count back (debug/bench only; stalls).
    public func readVisible(into dst: MTLBuffer) {}
}
