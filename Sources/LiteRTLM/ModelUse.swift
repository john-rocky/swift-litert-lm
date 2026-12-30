import Foundation

// A conversation can outlive its chat, so the engine owns the reservation.
package final class ModelUse: Sendable {
  private final class State: @unchecked Sendable {
    let lock = NSLock()
    var users = 0
  }
  private static let state = State()

  package init() {
    Self.state.lock.withLock { Self.state.users += 1 }
  }

  deinit {
    Self.state.lock.withLock { Self.state.users -= 1 }
  }

  package static func whileIdle<T>(_ body: () throws -> T) throws -> T {
    try state.lock.withLock {
      guard state.users == 0 else {
        throw NSError(domain: "ModelStorage", code: 1, userInfo: [
          NSLocalizedDescriptionKey: "Wait for downloads to finish and release all model engines and transcribers before deleting files."
        ])
      }
      return try body()
    }
  }
}
