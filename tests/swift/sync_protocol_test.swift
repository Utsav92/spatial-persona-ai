import Foundation
setbuf(stdout, nil)
@MainActor final class Mock: SyncTarget {
    var s = SyncState(); var applied = 0
    func snapshot() -> SyncState { s }
    func apply(_ n: SyncState) { var m = n; m.seq = 0; m.sender = ""; s = m; applied += 1 }
}
final class Hub { var conts: [Int: AsyncStream<Data>.Continuation] = [:] }
final class Link: SyncTransport {
    let hub: Hub; let idx: Int; let incoming: AsyncStream<Data>; var drop = false
    init(hub: Hub, idx: Int) { self.hub = hub; self.idx = idx; var c: AsyncStream<Data>.Continuation!; incoming = AsyncStream { c = $0 }; hub.conts[idx] = c }
    func send(_ data: Data, reliable: Bool) async { for (i, c) in hub.conts where i != idx { c.yield(data) } }
}
@MainActor func run() async {
    var fails = 0; func check(_ c: Bool, _ m: String) { print(c ? "PASS" : "FAIL", m); if !c { fails += 1 } }
    let hub = Hub(); let A = Mock(), B = Mock(), C = Mock()
    let ea = SyncEngine(id: "A", target: A, transport: Link(hub: hub, idx: 0), isHost: true), eb = SyncEngine(id: "B", target: B, transport: Link(hub: hub, idx: 1), isHost: false)
    ea.start(hz: 100); eb.start(hz: 100)
    func settle() async { try? await Task.sleep(nanoseconds: 150_000_000) }
    A.s.assetID = "gnm-sample-set02"; A.s.lighting = "Sunset"; A.s.weights = [0, 0.7, 0]; A.s.transforms["root"] = Array(repeating: 0.5, count: 16); await settle()
    check(B.s.assetID == "gnm-sample-set02" && B.s.lighting == "Sunset" && B.s.weights == [0, 0.7, 0], "A -> B replication")
    B.s.assemblyOpen = true; B.s.avatarScale = 1.6; await settle()
    check(A.s.assemblyOpen && abs(A.s.avatarScale - 1.6) < 1e-5, "B -> A replication")
    let sa = ea.sent, sb = eb.sent; await settle(); await settle()
    check(ea.sent == sa && eb.sent == sb, "no echo / ping-pong when idle (sent A=\(ea.sent) B=\(eb.sent))")
    // concurrent conflicting edits must converge
    A.s.lighting = "Daylight window"; B.s.lighting = "Night (cool)"; await settle(); await settle()
    check(A.s.lighting == B.s.lighting, "concurrent edits converge on one value: \(A.s.lighting)")
    // float noise on transforms must not cause traffic
    print("A.transforms", A.s.transforms.keys, "B", B.s.transforms.keys); let s0 = ea.sent + eb.sent; A.s.transforms["root"] = A.s.transforms["root"]!.map { $0 + 1e-6 }; await settle()
    check(ea.sent + eb.sent == s0, "sub-epsilon transform noise is not re-sent")
    // late joiner gets full state when asked
    let ec = SyncEngine(id: "C", target: C, transport: Link(hub: hub, idx: 2), isHost: false); ec.start(hz: 100); await ea.pump(force: true); await settle()
    check(C.s.assetID == "gnm-sample-set02" && C.s.assemblyOpen, "late joiner receives full state after force-pump")
    // stale / duplicate message ignored
    let old = SyncState(assetID: "old", seq: 1, sender: "Z"); let before = B.applied; eb.receive(try! JSONEncoder().encode(old))
    check(B.applied == before && B.s.assetID != "old", "stale message ignored")
    print(fails == 0 ? "ALL PASS" : "\(fails) FAILED"); exit(fails == 0 ? 0 : 1)
}
Task { await run() }; RunLoop.main.run()
