#include "frDesign.h"
#include "dr/FlexWavefront.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>

using namespace fr;

using Priority = std::array<std::int64_t, 4>;

int main() {
  FlexWavefrontGrid history;
  std::bitset<WAVEFRONTBITSIZE> expectedHistory;
  for (auto dir : {frDirEnum::N, frDirEnum::E, frDirEnum::S, frDirEnum::W, frDirEnum::U, frDirEnum::D}) {
    const auto oldest = expectedHistory >> (WAVEFRONTBITSIZE - DIRBITSIZE);
    expectedHistory = (expectedHistory << DIRBITSIZE) | std::bitset<WAVEFRONTBITSIZE>(static_cast<unsigned>(dir));
    if (history.shiftAddBuffer(dir) != static_cast<frDirEnum>(oldest.to_ulong()) ||
        history.getLastDir() != dir || history.getBackTraceBuffer() != expectedHistory) {
      std::cerr << "Unexpected wavefront traceback history\n";
      return 1;
    }
  }
  FlexWavefront wavefront;
  std::vector<Priority> priorityById;
  for (frCost cost : {0u, 2u, std::numeric_limits<frCost>::max()}) {
    for (frCoord distance : {0, 11}) {
      for (int layer : {1, 3}) {
        for (frCost pathCost : {0u, 7u, std::numeric_limits<frCost>::max()}) {
          const auto id = static_cast<int>(priorityById.size());
          FlexWavefrontGrid grid(id, 5, layer, 0, 0, false, distance, pathCost, cost);
          FlexWavefrontGrid tie(id + 1, 3, layer, 1, 4, true, distance, pathCost, cost);
          tie.shiftAddBuffer(frDirEnum::W);
          if (grid < tie || tie < grid) {
            std::cerr << "Coordinates or traversal history broke a priority tie\n";
            return 1;
          }
          wavefront.push(grid);
          priorityById.push_back({cost, distance, -std::int64_t{layer}, -std::int64_t{pathCost}});
        }
      }
    }
  }
  auto expected = priorityById;
  std::sort(expected.begin(), expected.end());
  for (const auto& next : expected) {
    if (wavefront.empty() || priorityById.at(wavefront.top().x()) != next) {
      std::cerr << "Unexpected wavefront pop order\n";
      return 1;
    }
    wavefront.pop();
  }
  return wavefront.empty() ? 0 : 1;
}
