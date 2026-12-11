#include "global.h"

// Exercise a global-router history longer than the detailed router's default.
// This is a standalone header test so all code here uses the same layout.
#undef GRWAVEFRONTBUFFERSIZE
#define GRWAVEFRONTBUFFERSIZE 3
#include "gr/FlexGRGridGraph.h"

#include <iostream>
#include <type_traits>

namespace {
using namespace fr;
using History = std::bitset<GRWAVEFRONTBITSIZE>;

struct GridInterface : FlexGRGridGraph {
  using FlexGRGridGraph::getLastDir;
};
static_assert(std::is_same_v<decltype(&GridInterface::getLastDir),
                             frDirEnum (FlexGRGridGraph::*)(const History&)>);
}

int main() {
  using namespace fr;
  constexpr unsigned directionValues = 1u << DIRBITSIZE;
  constexpr unsigned histories = 1u << GRWAVEFRONTBITSIZE;
  for (unsigned word = 0; word < histories; ++word) {
    const unsigned oldest = word / (histories / directionValues);
    for (unsigned next = 0; next <= static_cast<unsigned>(frDirEnum::U); ++next) {
      FlexGRWavefrontGrid wave(0, 0, 0, 0, 0, 0, History(word));
      if (wave.getLastDir() != static_cast<frDirEnum>(word % directionValues)
          || wave.isBufferFull() != (oldest != 0)
          || wave.shiftAddBuffer(static_cast<frDirEnum>(next)) != static_cast<frDirEnum>(oldest)
          || wave.getBackTraceBuffer() != History(word * directionValues + next)) {
        std::cerr << "Incorrect GR history for word " << word << " and direction " << next << '\n';
        return 1;
      }
    }
  }
  return 0;
}
