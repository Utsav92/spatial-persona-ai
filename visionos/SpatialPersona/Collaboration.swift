import Foundation
import GroupActivities
import Observation

/// SharePlay activity: everyone in the FaceTime call sees the same avatar, representation, lighting, playback and manipulated transforms.
struct PersonaActivity: GroupActivity {
    var metadata: GroupActivityMetadata {
        var m = GroupActivityMetadata(); m.title = "Spatial Persona AI studio"; m.type = .generic; m.supportsContinuationOnTV = false; return m
    }
}

/// GroupSessionMessenger wrapped as a SyncTransport (Data over SharePlay; reliable for discrete changes, unreliable for continuous ones).
final class SharePlayTransport: SyncTransport {
    let incoming: AsyncStream<Data>
    private let cont: AsyncStream<Data>.Continuation
    private let reliable: GroupSessionMessenger, fast: GroupSessionMessenger
    private var rx: [Task<Void, Never>] = []
    init(session: GroupSession<PersonaActivity>) {
        var c: AsyncStream<Data>.Continuation!; incoming = AsyncStream { c = $0 }; cont = c
        reliable = GroupSessionMessenger(session: session, deliveryMode: .reliable); fast = GroupSessionMessenger(session: session, deliveryMode: .unreliable)
        for m in [reliable, fast] { rx.append(Task { [cont] in for await (d, _) in m.messages(of: Data.self) { cont.yield(d) } }) }
    }
    func send(_ data: Data, reliable isReliable: Bool) async { _ = try? await (isReliable ? reliable : fast).send(data) }
    deinit { rx.forEach { $0.cancel() }; cont.finish() }
}

@MainActor @Observable
final class Collaboration {
    enum Status: Equatable { case idle, starting, active(participants: Int, host: Bool), failed(String) }
    var status: Status = .idle
    private var engine: SyncEngine?
    private var session: GroupSession<PersonaActivity>?
    private var participantsTask: Task<Void, Never>?
    var statusText: String {
        switch status {
        case .idle: return "Not shared"
        case .starting: return "Starting SharePlay…"
        case .active(let n, let host): return "SharePlay: \(n) participant\(n == 1 ? "" : "s")\(host ? " (host)" : "")"
        case .failed(let m): return "SharePlay unavailable: \(m)"
        }
    }

    /// Call once at launch: joins any session started by another participant.
    func observeSessions(model: AppModel) async {
        for await s in PersonaActivity.sessions() { join(s, model: model, host: false) }
    }

    /// Start sharing (requires an active FaceTime call on a signed build with the group-session entitlement).
    func start() async {
        status = .starting
        switch await PersonaActivity().prepareForActivation() {
        case .activationPreferred:
            do { _ = try await PersonaActivity().activate() } catch { status = .failed("\(error.localizedDescription)") }
        case .activationDisabled: status = .failed("no FaceTime call / SharePlay disabled")
        default: status = .failed("cancelled")
        }
    }

    private func join(_ s: GroupSession<PersonaActivity>, model: AppModel, host: Bool) {
        engine?.stop(); session = s
        let tr = SharePlayTransport(session: s)
        let e = SyncEngine(target: model, transport: tr, isHost: host || s.activeParticipants.count <= 1)
        engine = e; e.start(); s.join()
        participantsTask = Task { [weak self] in
            var known = Set<Participant>()
            for await ps in s.$activeParticipants.values {
                guard let self else { return }
                self.status = .active(participants: ps.count, host: e.synced && ps.count >= 1)
                if !ps.subtracting(known).isEmpty { await e.pump(force: true) }   // someone joined: give them the full state
                known = ps
            }
        }
    }
    func leave() { session?.leave(); engine?.stop(); engine = nil; participantsTask?.cancel(); status = .idle }
}
