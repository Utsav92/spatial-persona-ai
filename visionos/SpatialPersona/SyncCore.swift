import Foundation

/// Everything two participants must agree on. Foundation-only so the protocol can be tested without RealityKit/SharePlay.
struct SyncState: Codable {
    var assetID = ""
    var representation = ""
    var playing = true
    var speed = 1.0
    var frame = 0.0                       // only meaningful while paused (playback is free-running)
    var live = false
    var weights: [Float] = []
    var lighting = ""
    var lightIntensity: Float = 1
    var lightYaw: Float = 0
    var avatarScale: Float = 1
    var assemblyOpen = false
    var autoExpand = true
    var expansion: Float = 0
    var lidOpen: Float = 0
    var clipEnabled = false
    var clipAxis = 0
    var clipPos: Float = 0.5
    var clipFlip = false
    var scene = "avatar"                  // "avatar" | "product"
    var transforms: [String: [Float]] = [:]   // entity name -> 16 floats (column-major), set by direct manipulation
    var seq: UInt64 = 0                   // Lamport clock
    var sender = ""

    /// Content equality with tolerance (entity transforms round-trip with tiny float noise; exact == would cause echo loops).
    func sameContent(_ o: SyncState, eps: Float = 1e-4) -> Bool {
        guard assetID == o.assetID, representation == o.representation, playing == o.playing, live == o.live, lighting == o.lighting,
              assemblyOpen == o.assemblyOpen, autoExpand == o.autoExpand, clipEnabled == o.clipEnabled, clipAxis == o.clipAxis, clipFlip == o.clipFlip, scene == o.scene, abs(speed - o.speed) < 1e-6, abs(frame - o.frame) < 1e-6,
              abs(lightIntensity - o.lightIntensity) < eps, abs(lightYaw - o.lightYaw) < eps, abs(avatarScale - o.avatarScale) < eps, abs(expansion - o.expansion) < 1e-3, abs(lidOpen - o.lidOpen) < 1e-3, abs(clipPos - o.clipPos) < 1e-3,
              weights.count == o.weights.count, transforms.keys == o.transforms.keys else { return false }
        for i in weights.indices where abs(weights[i] - o.weights[i]) > eps { return false }
        for (k, a) in transforms { guard let b = o.transforms[k], a.count == b.count else { return false }; for i in a.indices where abs(a[i] - b[i]) > eps { return false } }
        return true
    }
}

@MainActor protocol SyncTarget: AnyObject {
    func snapshot() -> SyncState
    func apply(_ s: SyncState)
}

protocol SyncTransport: AnyObject {
    func send(_ data: Data, reliable: Bool) async
    var incoming: AsyncStream<Data> { get }
}

/// Last-writer-wins replication over any transport, ordered by a Lamport clock (seq, sender) so concurrent edits converge on every node.
/// Remote state is applied and remembered, so applying it does not trigger an echo.
@MainActor final class SyncEngine {
    let id: String
    private unowned let target: SyncTarget
    private let transport: SyncTransport
    private(set) var version: (seq: UInt64, sender: String) = (0, "")
    /// A joiner starts unsynced and stays silent until it has received the host's state, otherwise its default state would overwrite the session.
    private(set) var synced: Bool
    private var last: SyncState?
    private(set) var sent = 0, received = 0, ignoredStale = 0
    private var tasks: [Task<Void, Never>] = []

    init(id: String = UUID().uuidString, target: SyncTarget, transport: SyncTransport, isHost: Bool) { self.id = id; self.target = target; self.transport = transport; self.synced = isHost }

    func start(hz: Double = 15) {
        tasks.append(Task { [weak self] in
            guard let inc = self?.transport.incoming else { return }
            for await d in inc { self?.receive(d) }
        })
        tasks.append(Task { [weak self] in
            while !Task.isCancelled { await self?.pump(); try? await Task.sleep(nanoseconds: UInt64(1e9 / hz)) }
        })
    }
    func stop() { tasks.forEach { $0.cancel() }; tasks = [] }

    /// Send if local content changed (or `force`, e.g. when a participant joins and needs the full state).
    func pump(force: Bool = false) async {
        guard synced else { return }
        var s = target.snapshot()
        if !force, let l = last, l.sameContent(s) { return }
        let discrete = last == nil || last!.assetID != s.assetID || last!.representation != s.representation || last!.lighting != s.lighting || last!.assemblyOpen != s.assemblyOpen || last!.scene != s.scene || last!.clipEnabled != s.clipEnabled || last!.live != s.live
        s.seq = version.seq + 1; s.sender = id; version = (s.seq, id); last = s; sent += 1
        if let d = try? JSONEncoder().encode(s) { await transport.send(d, reliable: discrete || force) }
    }

    func receive(_ d: Data) {
        guard let s = try? JSONDecoder().decode(SyncState.self, from: d), s.sender != id else { return }
        guard (s.seq, s.sender) > (version.seq, version.sender) else { ignoredStale += 1; return }
        version = (s.seq, s.sender); last = s; received += 1; synced = true
        target.apply(s)
        last = target.snapshot()                // remember what the target actually looks like now -> no echo
    }
}
