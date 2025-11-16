// Copyright (c) Meta Platforms, Inc. and affiliates.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.
//
// Swift port for mlx-swift

import Foundation
import MLX
import MLXRandom

/// Get 1D sinusoidal positional embeddings from a grid of positions
/// - Parameters:
///   - embedDim: output dimension for each position
///   - pos: positions to be encoded (M elements)
/// - Returns: Array of shape (M, embedDim)
public func get1DSinCosPositionEmbedFromGrid(embedDim: Int, pos: MLXArray) -> MLXArray {
    assert(embedDim % 2 == 0, "embedDim must be divisible by 2")

    let halfDim = embedDim / 2
    var omega = MLXArray(0..<halfDim).asType(.float32)
    omega = omega / Float(embedDim / 2)
    omega = 1.0 / pow(10000.0, omega)

    let posReshaped = pos.reshaped([-1, 1])
    let out = posReshaped * omega.reshaped([1, -1])

    let embSin = sin(out)
    let embCos = cos(out)

    let emb = concatenated([embSin, embCos], axis: 1)
    return emb
}

/// Get 1D sinusoidal positional embeddings
/// - Parameters:
///   - embedDim: output dimension for each position
///   - gridSize: int of the grid length
///   - clsToken: whether to include CLS token
/// - Returns: Array of shape (gridSize, embedDim) or (1+gridSize, embedDim) with CLS token
public func get1DSinCosPositionEmbed(embedDim: Int, gridSize: Int, clsToken: Bool = false) -> MLXArray {
    let grid = MLXArray(0..<gridSize).asType(.float32)
    var posEmbed = get1DSinCosPositionEmbedFromGrid(embedDim: embedDim, pos: grid)

    if clsToken {
        let zeros = zeros([1, embedDim])
        posEmbed = concatenated([zeros, posEmbed], axis: 0)
    }

    return posEmbed
}

/// Get 2D sinusoidal positional embeddings
/// - Parameters:
///   - embedDim: output dimension for each position
///   - gridSize: int of the grid height and width
///   - clsToken: whether to include CLS token
/// - Returns: Array of shape (gridSize*gridSize, embedDim) or (1+gridSize*gridSize, embedDim) with CLS token
public func get2DSinCosPositionEmbed(embedDim: Int, gridSize: Int, clsToken: Bool = false) -> MLXArray {
    // Create grid
    let gridH = MLXArray(0..<gridSize).asType(.float32)
    let gridW = MLXArray(0..<gridSize).asType(.float32)

    // meshgrid equivalent - create coordinate matrices
    var gridHMesh = MLXArray.zeros([gridSize, gridSize])
    var gridWMesh = MLXArray.zeros([gridSize, gridSize])

    for i in 0..<gridSize {
        for j in 0..<gridSize {
            gridHMesh[i, j] = MLXArray(Float(i))
            gridWMesh[i, j] = MLXArray(Float(j))
        }
    }

    let embH = get1DSinCosPositionEmbedFromGrid(embedDim: embedDim / 2, pos: gridHMesh)
    let embW = get1DSinCosPositionEmbedFromGrid(embedDim: embedDim / 2, pos: gridWMesh)

    var posEmbed = concatenated([embH, embW], axis: 1)

    if clsToken {
        let zeros = MLXArray.zeros([1, embedDim])
        posEmbed = concatenated([zeros, posEmbed], axis: 0)
    }

    return posEmbed
}

/// Get 3D sinusoidal positional embeddings for video
/// - Parameters:
///   - embedDim: output dimension for each position
///   - gridSize: int of the grid height and width
///   - gridDepth: int of the grid depth (temporal dimension)
///   - clsToken: whether to include CLS token
///   - uniformPower: whether to use uniform power distribution across dimensions
/// - Returns: Array of shape (gridDepth*gridSize*gridSize, embedDim) or (1+gridDepth*gridSize*gridSize, embedDim) with CLS token
public func get3DSinCosPositionEmbed(
    embedDim: Int,
    gridSize: Int,
    gridDepth: Int,
    clsToken: Bool = false,
    uniformPower: Bool = false
) -> MLXArray {
    // Create grids
    let gridD = MLXArray(0..<gridDepth).asType(.float32)
    let gridH = MLXArray(0..<gridSize).asType(.float32)
    let gridW = MLXArray(0..<gridSize).asType(.float32)

    // Create meshgrid: order is important for indexing as [d, h, w]
    var gridHMesh = MLXArray.zeros([gridDepth, gridSize, gridSize])
    var gridDMesh = MLXArray.zeros([gridDepth, gridSize, gridSize])
    var gridWMesh = MLXArray.zeros([gridDepth, gridSize, gridSize])

    for d in 0..<gridDepth {
        for h in 0..<gridSize {
            for w in 0..<gridSize {
                gridDMesh[d, h, w] = MLXArray(Float(d))
                gridHMesh[d, h, w] = MLXArray(Float(h))
                gridWMesh[d, h, w] = MLXArray(Float(w))
            }
        }
    }

    // Determine embedding dimensions
    let hEmbedDim: Int
    let wEmbedDim: Int
    let dEmbedDim: Int

    if !uniformPower {
        hEmbedDim = embedDim / 4
        wEmbedDim = embedDim / 4
        dEmbedDim = embedDim / 2
    } else {
        let dimPerAxis = Int(ceil(Double(embedDim) / 6.0) * 2.0)
        hEmbedDim = dimPerAxis
        wEmbedDim = dimPerAxis
        dEmbedDim = dimPerAxis
    }

    let embH = get1DSinCosPositionEmbedFromGrid(embedDim: hEmbedDim, pos: gridHMesh)
    let embW = get1DSinCosPositionEmbedFromGrid(embedDim: wEmbedDim, pos: gridWMesh)
    let embD = get1DSinCosPositionEmbedFromGrid(embedDim: dEmbedDim, pos: gridDMesh)

    var posEmbed = concatenated([embD, embH, embW], axis: 1)

    // Trim to exact embedDim
    posEmbed = posEmbed[0..., 0..<embedDim]

    if clsToken {
        let zeros = MLXArray.zeros([1, embedDim])
        posEmbed = concatenated([zeros, posEmbed], axis: 0)
    }

    return posEmbed
}
