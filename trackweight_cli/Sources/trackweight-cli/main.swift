import Foundation
import OpenMultitouchSupport

// Streams trackpad-as-scale readings as one JSON line per update, e.g.:
//   {"weight_g": 12.34, "touching": true}
// Send the literal line "zero" on stdin to tare the scale (mirrors the
// Zero button in TrackWeight's own Scale tab).
//
// Weight logic is a direct port of TrackWeight's ScaleViewModel.swift:
// the first touch's `pressure` field from OpenMultitouchSupport is
// already in grams, so no extra calibration is applied here.

setbuf(stdout, nil)

let manager = OMSManager.shared
var zeroOffset: Float = 0.0
var rawWeight: Float = 0.0

_ = manager.startListening()

let stdinThread = Thread {
    while let line = readLine() {
        if line.trimmingCharacters(in: .whitespaces) == "zero" {
            zeroOffset = rawWeight
        }
    }
}
stdinThread.start()

for await touchData in manager.touchDataStream {
    if touchData.isEmpty {
        zeroOffset = 0.0
        print("{\"weight_g\": 0.0, \"touching\": false}")
    } else {
        rawWeight = touchData.first?.pressure ?? 0.0
        let weight = max(Float(0), rawWeight - zeroOffset)
        print("{\"weight_g\": \(weight), \"touching\": true}")
    }
}
