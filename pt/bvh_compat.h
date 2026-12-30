// CPU-side SAH BVH for the pure Vulkan compute fallback.
//
// The build strategy is adapted from Open Shading Language's
// src/testrender/bvh.cpp (BSD-3-Clause, Copyright Contributors to the Open
// Shading Language project).  The node layout is flat and directly uploadable
// to a storage buffer; traversal is implemented in pt.hlsl.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

struct ComputeBvhNode {
    float bmin[3];
    float bmax[3];
    uint32_t child;      // Interior: first child index. Leaf: first primitive index.
    uint32_t primCount;  // 0 for interior, number of triangles for a leaf.
};
static_assert(sizeof(ComputeBvhNode) == 32, "GPU BVH node layout must be 32 bytes");

struct ComputeBvhData {
    std::vector<ComputeBvhNode> nodes;
    std::vector<uint32_t> primIndices;
};

namespace compute_bvh_detail {

struct Box {
    float mn[3];
    float mx[3];

    Box() { clear(); }

    void clear() {
        for (int a = 0; a < 3; ++a) {
            mn[a] = 1e30f;
            mx[a] = -1e30f;
        }
    }

    bool valid() const { return mn[0] <= mx[0] && mn[1] <= mx[1] && mn[2] <= mx[2]; }

    void add(const float p[3]) {
        for (int a = 0; a < 3; ++a) {
            mn[a] = std::min(mn[a], p[a]);
            mx[a] = std::max(mx[a], p[a]);
        }
    }

    void add(const Box& b) {
        if (!b.valid()) return;
        for (int a = 0; a < 3; ++a) {
            mn[a] = std::min(mn[a], b.mn[a]);
            mx[a] = std::max(mx[a], b.mx[a]);
        }
    }

    void center(float c[3]) const {
        for (int a = 0; a < 3; ++a) c[a] = (mn[a] + mx[a]) * 0.5f;
    }

    float halfArea() const {
        const float x = mx[0] - mn[0];
        const float y = mx[1] - mn[1];
        const float z = mx[2] - mn[2];
        return x * y + y * z + z * x;
    }
};

struct BuildNode {
    Box centroid;
    uint32_t left = 0;
    uint32_t right = 0;
    uint32_t nodeIndex = 0;
    int depth = 0;
};

constexpr int kNumBins = 16;
constexpr int kMaxDepth = 64;

} // namespace compute_bvh_detail

// vertices: array of vertex structures whose first three floats are position.
// indices: triangle list (three uint32 vertex indices per triangle).
template <class VertexT>
inline ComputeBvhData BuildComputeBvh(const std::vector<VertexT>& vertices,
                                     const std::vector<uint32_t>& indices) {
    using namespace compute_bvh_detail;

    ComputeBvhData result;
    const uint32_t triangleCount = static_cast<uint32_t>(indices.size() / 3);
    result.primIndices.resize(triangleCount);

    if (triangleCount == 0) {
        result.nodes.push_back(ComputeBvhNode{});
        return result;
    }

    std::vector<Box> triangleBounds(triangleCount);
    Box shapeBounds;
    Box centroidBounds;

    for (uint32_t prim = 0; prim < triangleCount; ++prim) {
        result.primIndices[prim] = prim;

        const uint32_t ia = indices[3 * prim + 0];
        const uint32_t ib = indices[3 * prim + 1];
        const uint32_t ic = indices[3 * prim + 2];
        const float* pa = vertices[ia].p;
        const float* pb = vertices[ib].p;
        const float* pc = vertices[ic].p;

        Box b;
        b.add(pa);
        b.add(pb);
        b.add(pc);
        triangleBounds[prim] = b;
        shapeBounds.add(b);

        float c[3];
        b.center(c);
        centroidBounds.add(c);
    }

    std::vector<ComputeBvhNode> nodes;
    nodes.reserve(static_cast<size_t>(2) * triangleCount + 1);
    nodes.push_back(ComputeBvhNode{});
    for (int a = 0; a < 3; ++a) {
        nodes[0].bmin[a] = shapeBounds.mn[a];
        nodes[0].bmax[a] = shapeBounds.mx[a];
    }

    BuildNode current;
    current.left = 0;
    current.right = triangleCount;
    current.depth = 1;
    current.nodeIndex = 0;

    std::vector<BuildNode> stack;
    stack.reserve(kMaxDepth + 8);

    while (true) {
        const uint32_t numPrims = current.right - current.left;
        if (current.depth > 1) centroidBounds = current.centroid;  // bin over this node's own centroid bounds, not the whole scene's

        if (numPrims > 1 && current.depth < kMaxDepth) {
            Box binBounds[3][kNumBins];
            uint32_t binCount[3][kNumBins];
            float binFactor[3];
            std::memset(binCount, 0, sizeof(binCount));

            for (int axis = 0; axis < 3; ++axis) {
                const float extent = centroidBounds.mx[axis] - centroidBounds.mn[axis];
                binFactor[axis] = extent > 0.0f ? 0.999f * kNumBins / extent : 0.0f;
                if (!std::isfinite(binFactor[axis])) binFactor[axis] = 0.0f;  // extent too small to divide by: treat the axis as flat
            }

            for (uint32_t slot = current.left; slot < current.right; ++slot) {
                const uint32_t prim = result.primIndices[slot];
                float center[3];
                triangleBounds[prim].center(center);

                for (int axis = 0; axis < 3; ++axis) {
                    int bin = static_cast<int>((center[axis] - centroidBounds.mn[axis]) * binFactor[axis]);
                    bin = std::max(0, std::min(kNumBins - 1, bin));
                    ++binCount[axis][bin];
                    binBounds[axis][bin].add(triangleBounds[prim]);
                }
            }

            const float nodeHalfArea = [&] {
                Box b;
                std::memcpy(b.mn, nodes[current.nodeIndex].bmin, sizeof(b.mn));
                std::memcpy(b.mx, nodes[current.nodeIndex].bmax, sizeof(b.mx));
                return b.halfArea();
            }();
            const float invArea = nodeHalfArea > 0.0f ? 1.0f / nodeHalfArea : 0.0f;

            float bestCost = static_cast<float>(numPrims);
            int bestAxis = -1;
            int bestBin = -1;
            uint32_t bestLeftCount = 0;
            uint32_t bestRightCount = 0;

            for (int axis = 0; axis < 3; ++axis) {
                if (binFactor[axis] == 0.0f) continue;

                uint32_t leftCount = 0;
                Box leftBounds;
                uint32_t countsLeft[kNumBins];
                float areasLeft[kNumBins];

                for (int bin = 0; bin < kNumBins; ++bin) {
                    leftCount += binCount[axis][bin];
                    countsLeft[bin] = leftCount;
                    leftBounds.add(binBounds[axis][bin]);
                    areasLeft[bin] = leftBounds.halfArea();
                }

                Box rightBounds = binBounds[axis][kNumBins - 1];
                for (int bin = kNumBins - 2; bin >= 0; --bin) {
                    if (countsLeft[bin] == 0 || countsLeft[bin] == numPrims) {
                        rightBounds.add(binBounds[axis][bin]);
                        continue;
                    }

                    const float areaRight = rightBounds.halfArea();
                    constexpr float traversalCost = 4.0f;
                    const float cost = traversalCost +
                        invArea * (areasLeft[bin] * static_cast<float>(countsLeft[bin]) +
                                  areaRight * static_cast<float>(numPrims - countsLeft[bin]));

                    if (cost < bestCost) {
                        bestCost = cost;
                        bestAxis = axis;
                        bestBin = bin;
                        bestLeftCount = countsLeft[bin];
                        bestRightCount = numPrims - countsLeft[bin];
                    }

                    rightBounds.add(binBounds[axis][bin]);
                }
            }

            if (bestAxis != -1) {
                Box boundsLeft, boundsRight;
                Box centroidsLeft, centroidsRight;
                const uint32_t originalRight = current.right;

                for (uint32_t slot = current.left; slot < current.right;) {
                    const uint32_t prim = result.primIndices[slot];
                    float center[3];
                    triangleBounds[prim].center(center);
                    int bin = static_cast<int>((center[bestAxis] - centroidBounds.mn[bestAxis]) *
                                               binFactor[bestAxis]);
                    bin = std::max(0, std::min(kNumBins - 1, bin));

                    if (bin <= bestBin) {
                        boundsLeft.add(triangleBounds[prim]);
                        centroidsLeft.add(center);
                        ++slot;
                    } else {
                        boundsRight.add(triangleBounds[prim]);
                        centroidsRight.add(center);
                        std::swap(result.primIndices[slot],
                                  result.primIndices[--current.right]);
                    }
                }

                const uint32_t nextIndex = static_cast<uint32_t>(nodes.size());
                nodes.emplace_back(ComputeBvhNode{});
                nodes.emplace_back(ComputeBvhNode{});

                ComputeBvhNode& parent = nodes[current.nodeIndex];
                parent.child = nextIndex;
                parent.primCount = 0;

                for (int a = 0; a < 3; ++a) {
                    nodes[nextIndex + 0].bmin[a] = boundsLeft.mn[a];
                    nodes[nextIndex + 0].bmax[a] = boundsLeft.mx[a];
                    nodes[nextIndex + 1].bmin[a] = boundsRight.mn[a];
                    nodes[nextIndex + 1].bmax[a] = boundsRight.mx[a];
                }

                BuildNode left;
                left.centroid = centroidsLeft;
                left.left = current.left;
                left.right = current.right;
                left.depth = current.depth + 1;
                left.nodeIndex = nextIndex + 0;

                BuildNode right;
                right.centroid = centroidsRight;
                right.left = current.right;
                right.right = originalRight;
                right.depth = current.depth + 1;
                right.nodeIndex = nextIndex + 1;

                current = left;
                stack.push_back(right);
                continue;
            }
        }

        ComputeBvhNode& leaf = nodes[current.nodeIndex];
        leaf.child = current.left;
        leaf.primCount = numPrims;

        if (stack.empty()) break;
        current = stack.back();
        stack.pop_back();
    }

    result.nodes = std::move(nodes);
    return result;
}
