// Copyright (c) Meta Platforms, Inc. and affiliates.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.
//
// Swift port for mlx-swift

import Foundation
import MLX
import MLXNN
import MLXRandom

/// Initialize array with truncated normal distribution
func truncNormal(_ shape: [Int], std: Float = 0.02) -> MLXArray {
    let tmp = MLXRandom.normal(shape) * std
    return clip(tmp, min: MLXArray(-2 * std), max: MLXArray(2 * std))
}

/// Apply masks to input tensor
func applyMasks(_ x: MLXArray, masks: [MLXArray]?) -> MLXArray {
    guard let masks = masks, !masks.isEmpty else {
        return x
    }

    let B = x.shape[0]
    let N = x.shape[1]
    let C = x.shape[2]

    var output = x

    for mask in masks {
        // Create a boolean mask
        var keepMask = ones([B, N], type: Bool.self)
        // MLX scatter operation to zero out masked positions
        // This is simplified - actual implementation may need adjustment
        output = output * keepMask.expandedDimensions(axis: 2)
    }

    return output
}

/// Vision Transformer for MLX Swift
public class VisionTransformer: Module {
    public let numFeatures: Int
    public let embedDim: Int
    public let numHeads: Int
    public let outLayers: [Int]?
    public let handleNonsquareInputs: Bool

    public let imgHeight: Int
    public let imgWidth: Int
    public let patchSize: Int
    public let numFrames: Int
    public let tubeletSize: Int
    public let isVideo: Bool
    public let numPatches: Int

    public let patchEmbed: any Module
    public var posEmbed: MLXArray?
    public let uniformPower: Bool
    public let useRoPE: Bool

    public let blocks: [Block]
    public let norm: LayerNorm

    public let initStd: Float

    public init(
        imgSize: (Int, Int) = (224, 224),
        patchSize: Int = 16,
        numFrames: Int = 1,
        tubeletSize: Int = 2,
        inChannels: Int = 3,
        embedDim: Int = 768,
        depth: Int = 12,
        numHeads: Int = 12,
        mlpRatio: Float = 4.0,
        qkvBias: Bool = true,
        qkScale: Float? = nil,
        dropRate: Float = 0.0,
        attnDropRate: Float = 0.0,
        dropPathRate: Float = 0.0,
        initStd: Float = 0.02,
        outLayers: [Int]? = nil,
        uniformPower: Bool = false,
        useSiLU: Bool = false,
        wideSiLU: Bool = true,
        useRoPE: Bool = false,
        handleNonsquareInputs: Bool = true
    ) {
        self.numFeatures = embedDim
        self.embedDim = embedDim
        self.numHeads = numHeads
        self.outLayers = outLayers
        self.handleNonsquareInputs = handleNonsquareInputs

        self.imgHeight = imgSize.0
        self.imgWidth = imgSize.1
        self.patchSize = patchSize
        self.numFrames = numFrames
        self.tubeletSize = tubeletSize
        self.isVideo = numFrames > 1
        self.initStd = initStd

        // Stochastic depth decay rule
        let dpr = stride(from: 0.0, through: Float(dropPathRate), by: Float(dropPathRate) / Float(depth))
            .map { Float($0) }

        // Tokenize pixels with convolution
        if isVideo {
            self.patchEmbed = PatchEmbed3D(
                patchSize: patchSize,
                tubeletSize: tubeletSize,
                inChannels: inChannels,
                embedDim: embedDim
            )
            self.numPatches = (numFrames / tubeletSize) * (imgSize.0 / patchSize) * (imgSize.1 / patchSize)
        } else {
            self.patchEmbed = PatchEmbed(
                patchSize: patchSize,
                inChannels: inChannels,
                embedDim: embedDim
            )
            self.numPatches = (imgSize.0 / patchSize) * (imgSize.1 / patchSize)
        }

        // Position embedding
        self.uniformPower = uniformPower
        self.useRoPE = useRoPE
        if useRoPE {
            self.posEmbed = nil
        } else {
            var posEmbedData = zeros([1, numPatches, embedDim])
            self.initPositionEmbed(&posEmbedData, embedDim: embedDim, gridSize: imgSize.0 / patchSize)
            self.posEmbed = posEmbedData
        }

        // Attention Blocks
        var blocksList: [Block] = []
        for i in 0..<depth {
            let block = Block(
                dim: embedDim,
                numHeads: numHeads,
                mlpRatio: mlpRatio,
                qkvBias: qkvBias,
                qkScale: qkScale,
                drop: dropRate,
                attnDrop: attnDropRate,
                dropPath: i < dpr.count ? dpr[i] : 0.0,
                useSiLU: useSiLU,
                wideSiLU: wideSiLU,
                gridSize: imgSize.0 / patchSize,
                useRoPE: useRoPE,
                gridDepth: numFrames / tubeletSize
            )
            blocksList.append(block)
        }
        self.blocks = blocksList

        self.norm = LayerNorm(dimensions: embedDim, eps: 1e-6)

        // Initialize weights
        initWeights()
        rescaleBlocks()
    }

    func initPositionEmbed(_ posEmbed: inout MLXArray, embedDim: Int, gridSize: Int) {
        if isVideo {
            let gridDepth = numFrames / tubeletSize
            let sincos = get3DSinCosPositionEmbed(
                embedDim: embedDim,
                gridSize: gridSize,
                gridDepth: gridDepth,
                clsToken: false,
                uniformPower: uniformPower
            )
            posEmbed[0...] = sincos.expandedDimensions(axis: 0)
        } else {
            let sincos = get2DSinCosPositionEmbed(
                embedDim: embedDim,
                gridSize: gridSize,
                clsToken: false
            )
            posEmbed[0...] = sincos.expandedDimensions(axis: 0)
        }
    }

    func initWeights() {
        // Initialize weights with truncated normal
        for block in blocks {
            // Note: In MLX Swift, weight initialization is typically handled differently
            // This is a placeholder for the actual implementation
        }
    }

    func rescaleBlocks() {
        func rescale(_ param: MLXArray, layerId: Int) -> MLXArray {
            return param / sqrt(Float(2 * layerId))
        }

        for (layerId, block) in blocks.enumerated() {
            // Rescale attention projection and MLP weights
            // Note: This requires accessing internal weights which may need adjustment
            // based on actual MLX Swift module structure
        }
    }

    public func getNumLayers() -> Int {
        return blocks.count
    }

    public func callAsFunction(_ x: MLXArray, masks: [MLXArray]? = nil) -> MLXArray {
        // Determine dimensions
        let T: Int?
        let HPatches: Int?
        let WPatches: Int?

        if x.ndim == 4 {
            // Image (B, H, W, C)
            let H = x.shape[1]
            let W = x.shape[2]
            T = 1
            HPatches = H / patchSize
            WPatches = W / patchSize
        } else if x.ndim == 5 {
            // Video (B, T, H, W, C)
            var TFrames = x.shape[1]
            let H = x.shape[2]
            let W = x.shape[3]
            TFrames = TFrames / tubeletSize
            T = TFrames
            HPatches = H / patchSize
            WPatches = W / patchSize
        } else {
            fatalError("Unexpected input shape: \(x.shape)")
        }

        let finalT = handleNonsquareInputs ? T : nil
        let finalHPatches = handleNonsquareInputs ? HPatches : nil
        let finalWPatches = handleNonsquareInputs ? WPatches : nil

        // Tokenize input
        var output: MLXArray
        if !useRoPE {
            let posEmbedInterpolated = interpolatePositionEncoding(x, posEmbed: posEmbed!)
            output = (patchEmbed as! any Module).callAsFunction(x) as! MLXArray
            output = output + posEmbedInterpolated
        } else {
            output = (patchEmbed as! any Module).callAsFunction(x) as! MLXArray
        }

        // Mask away unwanted tokens (if masks provided)
        var masksConcatenated: MLXArray? = nil
        if let masks = masks, !masks.isEmpty {
            output = applyMasks(output, masks: masks)
            masksConcatenated = concatenated(masks, axis: 0)
        }

        // Forward propagation
        var outs: [MLXArray] = []
        for (i, block) in blocks.enumerated() {
            output = block(
                output,
                mask: masksConcatenated,
                attnMask: nil,
                T: finalT,
                hPatches: finalHPatches,
                wPatches: finalWPatches
            )

            if let outLayers = outLayers, outLayers.contains(i) {
                outs.append(norm(output))
            }
        }

        if outLayers != nil {
            return concatenated(outs, axis: 0)  // Simplified - may need adjustment
        }

        output = norm(output)
        return output
    }

    func interpolatePositionEncoding(_ x: MLXArray, posEmbed: MLXArray) -> MLXArray {
        let N = posEmbed.shape[1]
        let dim = posEmbed.shape[2]

        if isVideo {
            let TIn = x.shape[1]
            let HIn = x.shape[2]
            let WIn = x.shape[3]

            // If pos_embed already correct size, just return
            if HIn == imgHeight && WIn == imgWidth && TIn == numFrames {
                return posEmbed
            }

            // Just chop off last N tokens if temporal dimension is smaller
            if HIn == imgHeight && WIn == imgWidth && TIn < numFrames {
                let newN = (TIn / tubeletSize) * (HIn / patchSize) * (WIn / patchSize)
                return posEmbed[0..., 0..<newN, 0...]
            }

            // Convert to patches
            let T = TIn / tubeletSize
            let H = HIn / patchSize
            let W = WIn / patchSize

            // Compute the initialized shape
            let NT = numFrames / tubeletSize
            let NH = imgHeight / patchSize
            let NW = imgWidth / patchSize

            assert(NH * NW * NT == N, "Positional embedding initialized incorrectly")

            // Compute scale factor
            let scaleFactorT = Float(T) / Float(NT)
            let scaleFactorH = Float(H) / Float(NH)
            let scaleFactorW = Float(W) / Float(NW)

            // Reshape for interpolation
            let posEmbedReshaped = posEmbed.reshaped([1, NT, NH, NW, dim])

            // Interpolate using MLX operations
            // Note: MLX Swift may have different interpolation APIs
            // This is a placeholder implementation
            let interpolated = posEmbedReshaped  // TODO: Implement actual interpolation

            // Reshape back
            return interpolated.reshaped([1, -1, dim])

        } else {
            let HIn = x.shape[1]
            let WIn = x.shape[2]

            // If pos_embed already correct size, just return
            if HIn == imgHeight && WIn == imgWidth {
                return posEmbed
            }

            // Convert to patches
            let H = HIn / patchSize
            let W = WIn / patchSize

            // Compute the initialized shape
            let NH = imgHeight / patchSize
            let NW = imgWidth / patchSize

            assert(NH * NW == N, "Positional embedding initialized incorrectly")

            // Reshape for interpolation
            let posEmbedReshaped = posEmbed.reshaped([1, NH, NW, dim])

            // Interpolate
            // TODO: Implement actual bilinear interpolation
            let interpolated = posEmbedReshaped

            // Reshape back
            return interpolated.reshaped([1, -1, dim])
        }
    }
}
