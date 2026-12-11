#include "frDesign.h"
#include "dr/FlexWavefront.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>

using namespace fr;

namespace {
using Priority = std::array<std::int64_t, 4>;

Priority priority(const FlexWavefrontGrid& grid) {
  return {grid.getCost(), grid.getDist(), -std::int64_t{grid.z()}, -std::int64_t{grid.getPathCost()}};
}
} // namespace

int main() {
  FlexWavefront wavefront;
  std::vector<Priority> expected;
  for (frCost cost : {0u, 2u, std::numeric_limits<frCost>::max()}) {
    for (frCoord distance : {0, 11}) {
      for (int layer : {1, 3}) {
        for (frCost pathCost : {0u, 7u, std::numeric_limits<frCost>::max()}) {
          FlexWavefrontGrid grid(3, 5, layer, 0, 0, 0, false, 0, distance, pathCost, cost);
          FlexWavefrontGrid tie(5, 3, layer, 2, 1, 4, true, 3, distance, pathCost, cost);
          tie.shiftAddBuffer(frDirEnum::W);
          if (grid < tie || tie < grid) {
            std::cerr << "Coordinates or traversal history broke a priority tie\n";
            return 1;
          }
          wavefront.push(grid);
          expected.push_back(priority(grid));
        }
      }
    }
  }
  std::sort(expected.begin(), expected.end());
  for (const auto& next : expected) {
    if (wavefront.empty() || priority(wavefront.top()) != next) {
      std::cerr << "Unexpected wavefront pop order\n";
      return 1;
    }
    wavefront.pop();
  }
  return wavefront.empty() ? 0 : 1;
}
