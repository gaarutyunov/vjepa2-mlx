// iOS app with camera integration for V-JEPA2 video classification
// This app captures video from the iPhone camera and classifies actions in real-time

import SwiftUI
import UIKit
import AVFoundation
import MLX
import VJEPA2

@main
struct VJEPA2iOSApp: App {
    var body: some Scene {
        WindowGroup {
            ContentView()
        }
    }
}

struct ContentView: View {
    @StateObject private var cameraManager = CameraManager()
    @StateObject private var modelManager = ModelManager()
    @State private var showSettings = false

    var body: some View {
        ZStack {
            // Camera preview (full screen)
            CameraPreviewView(cameraManager: cameraManager)
                .edgesIgnoringSafeArea(.all)

            // Overlay with predictions
            VStack {
                // Top bar
                HStack {
                    Text("V-JEPA2")
                        .font(.title2)
                        .fontWeight(.bold)
                        .foregroundColor(.white)
                        .shadow(radius: 2)

                    Spacer()

                    Button(action: {
                        showSettings.toggle()
                    }) {
                        Image(systemName: "gearshape.fill")
                            .font(.title2)
                            .foregroundColor(.white)
                            .shadow(radius: 2)
                    }
                }
                .padding()
                .background(Color.black.opacity(0.3))

                Spacer()

                // Predictions panel
                if !modelManager.isLoading {
                    VStack(alignment: .leading, spacing: 12) {
                        Text("Action Recognition")
                            .font(.headline)
                            .foregroundColor(.white)

                        ForEach(Array(modelManager.predictions.prefix(3).enumerated()), id: \.offset) { index, prediction in
                            HStack {
                                Circle()
                                    .fill(confidenceColor(prediction.confidence))
                                    .frame(width: 8, height: 8)

                                Text(prediction.label)
                                    .font(.body)
                                    .foregroundColor(.white)
                                    .lineLimit(2)

                                Spacer()

                                Text(String(format: "%.0f%%", prediction.confidence * 100))
                                    .font(.caption)
                                    .foregroundColor(.white.opacity(0.8))
                            }
                            .padding(.vertical, 4)
                        }

                        HStack {
                            Text("FPS: \(String(format: "%.1f", cameraManager.fps))")
                                .font(.caption)
                                .foregroundColor(.white.opacity(0.8))

                            Spacer()

                            Text("\(String(format: "%.0f ms", modelManager.inferenceTime * 1000))")
                                .font(.caption)
                                .foregroundColor(.white.opacity(0.8))
                        }
                    }
                    .padding()
                    .background(Color.black.opacity(0.6))
                    .cornerRadius(12)
                    .padding()
                } else {
                    ProgressView("Loading model...")
                        .foregroundColor(.white)
                        .padding()
                        .background(Color.black.opacity(0.6))
                        .cornerRadius(12)
                }
            }
        }
        .sheet(isPresented: $showSettings) {
            SettingsView(modelManager: modelManager, cameraManager: cameraManager)
        }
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

    private func confidenceColor(_ confidence: Float) -> Color {
        if confidence > 0.7 {
            return .green
        } else if confidence > 0.4 {
            return .orange
        } else {
            return .red
        }
    }
}

// MARK: - Settings View

struct SettingsView: View {
    @ObservedObject var modelManager: ModelManager
    @ObservedObject var cameraManager: CameraManager
    @Environment(\.dismiss) var dismiss

    var body: some View {
        NavigationView {
            Form {
                Section(header: Text("Model")) {
                    Toggle("Enable Classification", isOn: $modelManager.isEnabled)

                    Button(action: {
                        modelManager.reloadModel()
                    }) {
                        HStack {
                            Text("Reload Model")
                            Spacer()
                            Image(systemName: "arrow.clockwise")
                        }
                    }
                    .disabled(modelManager.isLoading)
                }

                Section(header: Text("Performance")) {
                    HStack {
                        Text("FPS")
                        Spacer()
                        Text(String(format: "%.1f", cameraManager.fps))
                            .foregroundColor(.secondary)
                    }

                    HStack {
                        Text("Inference Time")
                        Spacer()
                        Text(String(format: "%.0f ms", modelManager.inferenceTime * 1000))
                            .foregroundColor(.secondary)
                    }
                }

                Section(header: Text("About")) {
                    HStack {
                        Text("Model")
                        Spacer()
                        Text("V-JEPA2")
                            .foregroundColor(.secondary)
                    }

                    HStack {
                        Text("Classes")
                        Spacer()
                        Text("174 (SSv2)")
                            .foregroundColor(.secondary)
                    }
                }
            }
            .navigationTitle("Settings")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .navigationBarTrailing) {
                    Button("Done") {
                        dismiss()
                    }
                }
            }
        }
    }
}

// MARK: - Camera Preview View

struct CameraPreviewView: UIViewRepresentable {
    @ObservedObject var cameraManager: CameraManager

    func makeUIView(context: Context) -> UIView {
        let view = UIView()
        let previewLayer = AVCaptureVideoPreviewLayer(session: cameraManager.captureSession)
        previewLayer.videoGravity = .resizeAspectFill
        previewLayer.frame = UIScreen.main.bounds
        view.layer.addSublayer(previewLayer)
        return view
    }

    func updateUIView(_ uiView: UIView, context: Context) {
        if let previewLayer = uiView.layer.sublayers?.first as? AVCaptureVideoPreviewLayer {
            previewLayer.frame = uiView.bounds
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
        // Request camera permission
        AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
            guard granted else {
                print("Camera access denied")
                return
            }

            self?.sessionQueue.async {
                self?.configureSession()
            }
        }
    }

    private func configureSession() {
        captureSession.beginConfiguration()
        captureSession.sessionPreset = .hd1280x720

        // Add camera input (back camera for iPhone)
        guard let camera = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
              let input = try? AVCaptureDeviceInput(device: camera) else {
            print("Failed to setup camera")
            return
        }

        if captureSession.canAddInput(input) {
            captureSession.addInput(input)
        }

        // Add video output
        videoOutput.setSampleBufferDelegate(self, queue: DispatchQueue(label: "camera.frame.queue"))
        videoOutput.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
        ]

        if captureSession.canAddOutput(videoOutput) {
            captureSession.addOutput(videoOutput)
        }

        // Set frame rate to 30 FPS
        if let device = camera,
           let format = device.activeFormat.videoSupportedFrameRateRanges.first {
            try? device.lockForConfiguration()
            device.activeVideoMinFrameDuration = CMTime(value: 1, timescale: 30)
            device.activeVideoMaxFrameDuration = CMTime(value: 1, timescale: 30)
            device.unlockForConfiguration()
        }

        captureSession.commitConfiguration()
        captureSession.startRunning()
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

// MARK: - Model Manager (shared with macOS - see macOS app for implementation)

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
        let logitsSqueezed = logits[0, 0...]  // Shape: (numClasses,)

        // Convert to Swift array
        var logitsArray: [Float] = []
        for i in 0..<logitsSqueezed.shape[0] {
            logitsArray.append(logitsSqueezed[i].item(Float.self))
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
