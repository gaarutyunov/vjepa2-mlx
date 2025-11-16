// Copyright (c) Meta Platforms, Inc. and affiliates.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.
//
// Swift port for mlx-swift

import Foundation
import MLX
import MLXNN

/// Image to Patch Embedding for 2D images
public class PatchEmbed: Module {
    let patchSize: Int
    let proj: Conv2d

    public init(patchSize: Int = 16, inChannels: Int = 3, embedDim: Int = 768) {
        self.patchSize = patchSize
        self.proj = Conv2d(
            inputChannels: inChannels,
            outputChannels: embedDim,
            kernelSize: IntOrPair(patchSize),
            stride: IntOrPair(patchSize)
        )
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        // MLX expects NHWC format
        // Input could be (B, C, H, W) or (B, H, W, C)
        var input = x

        // Check if input is in NCHW format and transpose if needed
        if input.ndim == 4 && (input.shape[1] == 1 || input.shape[1] == 3) {
            // Likely NCHW format, transpose to NHWC
            input = input.transposed(0, 2, 3, 1)
        }

        let B = input.shape[0]
        let H = input.shape[1]
        let W = input.shape[2]
        let C = input.shape[3]

        // Apply convolution: (B, H, W, C) -> (B, H', W', embedDim)
        var output = proj(input)

        // Flatten spatial dimensions: (B, H', W', embedDim) -> (B, H'*W', embedDim)
        let embedDim = output.shape[3]
        output = output.reshaped([B, -1, embedDim])

        return output
    }
}

/// Video to Patch Embedding for 3D videos
public class PatchEmbed3D: Module {
    let patchSize: Int
    let tubeletSize: Int
    let proj: Conv3d

    public init(
        patchSize: Int = 16,
        tubeletSize: Int = 2,
        inChannels: Int = 3,
        embedDim: Int = 768
    ) {
        self.patchSize = patchSize
        self.tubeletSize = tubeletSize

        self.proj = Conv3d(
            inputChannels: inChannels,
            outputChannels: embedDim,
            kernelSize: [tubeletSize, patchSize, patchSize],
            stride: [tubeletSize, patchSize, patchSize]
        )
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        // MLX Conv3d expects input in (B, D, H, W, C) format
        // Input from video processing is (B, T, H, W, C) - already correct!
        let B = x.shape[0]
        let T = x.shape[1]
        let H = x.shape[2]
        let W = x.shape[3]
        let C = x.shape[4]

        // Apply 3D convolution: (B, T, H, W, C) -> (B, T', H', W', embedDim)
        var output = proj(x)

        // Get output dimensions
        let TOut = output.shape[1]
        let HOut = output.shape[2]
        let WOut = output.shape[3]
        let embedDim = output.shape[4]

        // Flatten spatial and temporal dims: (B, T', H', W', embedDim) -> (B, T'*H'*W', embedDim)
        output = output.reshaped([B, TOut * HOut * WOut, embedDim])

        return output
    }
}
