// macOS app with camera integration for V-JEPA2 video classification
// This app captures video from the camera and classifies actions in real-time

import SwiftUI
import AppKit
import AVFoundation
import MLX
import VJEPA2

@main
struct VJEPA2macOSApp: App {
    var body: some Scene {
        WindowGroup {
            ContentView()
        }
    }
}

struct ContentView: View {
    @StateObject private var cameraManager = CameraManager()
    @StateObject private var modelManager = ModelManager()

    var body: some View {
        HSplitView {
            // Camera preview
            CameraPreviewView(cameraManager: cameraManager)
                .frame(minWidth: 640, minHeight: 480)

            // Prediction panel
            VStack(alignment: .leading, spacing: 20) {
                Text("V-JEPA2 Action Recognition")
                    .font(.title)
                    .fontWeight(.bold)

                if modelManager.isLoading {
                    ProgressView("Loading model...")
                } else {
                    VStack(alignment: .leading, spacing: 10) {
                        Text("Top Predictions:")
                            .font(.headline)

                        ForEach(Array(modelManager.predictions.enumerated()), id: \.offset) { index, prediction in
                            HStack {
                                Text("\(index + 1).")
                                    .font(.caption)
                                    .foregroundColor(.secondary)

                                Text(prediction.label)
                                    .font(.body)

                                Spacer()

                                Text(String(format: "%.1f%%", prediction.confidence * 100))
                                    .font(.caption)
                                    .foregroundColor(.secondary)
                            }
                            .padding(.vertical, 4)
                        }
                    }

                    Divider()

                    Text("FPS: \(String(format: "%.1f", cameraManager.fps))")
                        .font(.caption)
                        .foregroundColor(.secondary)

                    Text("Inference Time: \(String(format: "%.0f ms", modelManager.inferenceTime * 1000))")
                        .font(.caption)
                        .foregroundColor(.secondary)
                }

                Spacer()

                Toggle("Enable Classification", isOn: $modelManager.isEnabled)
                    .padding(.top)

                Button(action: {
                    modelManager.reloadModel()
                }) {
                    Label("Reload Model", systemImage: "arrow.clockwise")
                }
                .disabled(modelManager.isLoading)
            }
            .padding()
            .frame(minWidth: 300, maxWidth: 400)
        }
        .frame(minWidth: 940, minHeight: 480)
        .onAppear {
            cameraManager.setupCamera()
            modelManager.loadModel()
            cameraManager.onFrameCapture = { frames in
                modelManager.classify(frames: frames)
            }
        }
        .onDisappear {
            cameraManager.stopCamera()
        }
    }
}

// MARK: - Camera Preview View

struct CameraPreviewView: NSViewRepresentable {
    @ObservedObject var cameraManager: CameraManager

    func makeNSView(context: Context) -> NSView {
        let view = NSView()
        view.wantsLayer = true

        let previewLayer = AVCaptureVideoPreviewLayer(session: cameraManager.captureSession)
        previewLayer.videoGravity = .resizeAspectFill
        previewLayer.frame = view.bounds
        view.layer = previewLayer

        return view
    }

    func updateNSView(_ nsView: NSView, context: Context) {
        if let previewLayer = nsView.layer as? AVCaptureVideoPreviewLayer {
            previewLayer.frame = nsView.bounds
        }
    }
}

// MARK: - Camera Manager

class CameraManager: NSObject, ObservableObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let captureSession = AVCaptureSession()
    private let videoOutput = AVCaptureVideoDataOutput()
    private let sessionQueue = DispatchQueue(label: "camera.session.queue")

    @Published var fps: Double = 0.0

    var onFrameCapture: (([CVPixelBuffer]) -> Void)?

    private var frameBuffer: [CVPixelBuffer] = []
    private let bufferSize = 16  // Number of frames to buffer
    private var lastFrameTime = Date()
    private var frameCount = 0

    func setupCamera() {
        sessionQueue.async { [weak self] in
            guard let self = self else { return }

            self.captureSession.beginConfiguration()
            self.captureSession.sessionPreset = .hd1280x720

            // Add camera input
            guard let camera = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front),
                  let input = try? AVCaptureDeviceInput(device: camera) else {
                print("Failed to setup camera")
                return
            }

            if self.captureSession.canAddInput(input) {
                self.captureSession.addInput(input)
            }

            // Add video output
            self.videoOutput.setSampleBufferDelegate(self, queue: DispatchQueue(label: "camera.frame.queue"))
            self.videoOutput.videoSettings = [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
            ]

            if self.captureSession.canAddOutput(self.videoOutput) {
                self.captureSession.addOutput(self.videoOutput)
            }

            self.captureSession.commitConfiguration()
            self.captureSession.startRunning()
        }
    }

    func stopCamera() {
        sessionQueue.async { [weak self] in
            self?.captureSession.stopRunning()
        }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }

        // Update FPS
        frameCount += 1
        let now = Date()
        let elapsed = now.timeIntervalSince(lastFrameTime)
        if elapsed >= 1.0 {
            DispatchQueue.main.async {
                self.fps = Double(self.frameCount) / elapsed
            }
            frameCount = 0
            lastFrameTime = now
        }

        // Add to frame buffer
        frameBuffer.append(pixelBuffer)

        // Keep only the last N frames
        if frameBuffer.count > bufferSize {
            frameBuffer.removeFirst()
        }

        // Trigger classification when we have enough frames
        if frameBuffer.count == bufferSize {
            onFrameCapture?(frameBuffer)
        }
    }
}

// MARK: - Model Manager

class ModelManager: ObservableObject {
    @Published var predictions: [Prediction] = []
    @Published var isLoading = false
    @Published var isEnabled = true
    @Published var inferenceTime: Double = 0.0

    private var encoder: VisionTransformer?
    private var classifier: AttentiveClassifier?
    private var labels: [String] = []

    private let inferenceQueue = DispatchQueue(label: "model.inference.queue", qos: .userInitiated)

    struct Prediction: Identifiable {
        let id = UUID()
        let label: String
        let confidence: Float
    }

    func loadModel() {
        isLoading = true

        inferenceQueue.async { [weak self] in
            guard let self = self else { return }

            // Load labels
            self.loadLabels()

            // Create encoder
            self.encoder = VisionTransformer(
                imgSize: (224, 224),
                patchSize: 16,
                numFrames: 16,
                tubeletSize: 2,
                embedDim: 1024,
                depth: 24,
                numHeads: 16,
                useRoPE: false
            )

            // Create classifier
            self.classifier = AttentiveClassifier(
                embedDim: 1024,
                numHeads: 16,
                depth: 1,
                numClasses: 174
            )

            DispatchQueue.main.async {
                self.isLoading = false
            }
        }
    }

    func reloadModel() {
        loadModel()
    }

    private func loadLabels() {
        // Load SSv2 labels from JSON
        guard let labelsURL = Bundle.main.url(forResource: "ssv2_labels", withExtension: "json"),
              let labelsData = try? Data(contentsOf: labelsURL),
              let labelsDict = try? JSONDecoder().decode([String: String].self, from: labelsData) else {
            print("Failed to load labels")
            return
        }

        // Sort by key (class index) and extract values
        labels = labelsDict.sorted { Int($0.key)! < Int($1.key)! }.map { $0.value }
    }

    func classify(frames: [CVPixelBuffer]) {
        guard isEnabled, let encoder = encoder, let classifier = classifier else { return }

        inferenceQueue.async { [weak self] in
            guard let self = self else { return }

            let startTime = Date()

            // Convert frames to MLX array
            let videoArray = self.convertFramesToMLXArray(frames)

            // Run inference
            let encoderOutput = encoder(videoArray)
            let logits = classifier(encoderOutput)

            // Get top-k predictions
            let topK = 5
            let predictions = self.getTopKPredictions(logits: logits, k: topK)

            let inferenceTime = Date().timeIntervalSince(startTime)

            DispatchQueue.main.async {
                self.predictions = predictions
                self.inferenceTime = inferenceTime
            }
        }
    }

    private func convertFramesToMLXArray(_ frames: [CVPixelBuffer]) -> MLXArray {
        // This is a simplified version - actual implementation would need proper pixel buffer conversion
        // For now, create a random array with the correct shape
        let batchSize = 1
        let numFrames = 16
        let height = 224
        let width = 224
        let channels = 3

        // TODO: Implement actual pixel buffer to MLX array conversion
        // This would involve:
        // 1. Extracting pixels from CVPixelBuffer
        // 2. Resizing to 224x224
        // 3. Normalizing with ImageNet stats
        // 4. Converting to MLX array

        return MLXRandom.normal([batchSize, numFrames, height, width, channels])
    }

    private func getTopKPredictions(logits: MLXArray, k: Int) -> [Prediction] {
        // Get the logits for the first (and only) batch item
        let logitsSquee zed = logits[0, 0...]  // Shape: (numClasses,)

        // Convert to Swift array
        var logitsArray: [Float] = []
        for i in 0..<logitsSquee zed.shape[0] {
            logitsArray.append(logitsSquee zed[i].item(Float.self))
        }

        // Apply softmax
        let maxLogit = logitsArray.max()!
        let expLogits = logitsArray.map { exp($0 - maxLogit) }
        let sumExp = expLogits.reduce(0, +)
        let probabilities = expLogits.map { $0 / sumExp }

        // Get top-k indices
        let sortedIndices = probabilities.enumerated()
            .sorted { $0.element > $1.element }
            .prefix(k)

        // Create predictions
        return sortedIndices.map { index, prob in
            let label = index < labels.count ? labels[index] : "Unknown"
            return Prediction(label: label, confidence: prob)
        }
    }
}
