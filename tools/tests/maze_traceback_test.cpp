#include "dr/FlexDR.h"

#include <iostream>
#include <numeric>
#include <vector>

namespace {
using namespace fr;

class TracebackGrid : public FlexGridGraph {
 public:
  explicit TracebackGrid(int lastX) : FlexGridGraph(nullptr, nullptr) {
    xCoords.resize(lastX + 1);
    std::iota(xCoords.begin(), xCoords.end(), 0);
    yCoords = {0, 1};
    zCoords = {0};
    zDirs = {true};
    const auto cells = xCoords.size() * yCoords.size();
    srcs.resize(cells);
    initPrevDirs(cells);

    setSrc(0, 0, 0);
    setPrevAstarNodeDir(0, 1, 0, frDirEnum::N);
    for (int x = 1; x <= lastX; ++x) {
      setPrevAstarNodeDir(x, 1, 0, frDirEnum::E);
    }
  }

  using FlexGridGraph::traceBackPath;
};
}

int main() {
  using namespace fr;
  // Exercise both sides of word boundaries, overwrites and bulk reset.
  TracebackGrid packed(70);
  for (int x = 0; x <= 70; ++x) {
    packed.setPrevAstarNodeDir(x, 0, 0, x % 2 ? frDirEnum::D : frDirEnum::U);
  }
  for (int x = 0; x <= 70; x += 3) {
    packed.setPrevAstarNodeDir(x, 0, 0, frDirEnum::UNKNOWN);
  }
  for (int x = 0; x <= 70; ++x) {
    const auto dir = x % 3 == 0 ? frDirEnum::UNKNOWN : (x % 2 ? frDirEnum::D : frDirEnum::U);
    if (packed.getPrevAstarNodeDir(x, 0, 0) != dir || packed.getPrevAstarNodeDir(x, 1, 0) !=
        (x ? frDirEnum::E : frDirEnum::N)) {
      return 1;
    }
  }
  packed.resetPrevNodeDir();
  for (int x = 0; x <= 70; ++x) {
    if (packed.getPrevAstarNodeDir(x, 0, 0) != frDirEnum::UNKNOWN ||
        packed.getPrevAstarNodeDir(x, 1, 0) != frDirEnum::UNKNOWN) {
      return 1;
    }
  }

  // The straight segment spans both the direction buffer and the grid table.
  const int lastX = WAVEFRONTBUFFERSIZE + 1;
  TracebackGrid grid(lastX);
  FlexWavefrontGrid destination(lastX, 1, 0, 0, 0, false, 0, 0, 0);
  for (int i = 0; i < WAVEFRONTBUFFERSIZE; ++i) {
    destination.shiftAddBuffer(frDirEnum::E);
  }

  const FlexMazeIdx source(0, 0, 0);
  std::vector<FlexMazeIdx> connected{source};
  std::vector<FlexMazeIdx> path;
  FlexMazeIdx lower = source, upper = source;
  grid.traceBackPath(destination, path, connected, lower, upper);

  std::vector<FlexMazeIdx> expectedCells{source};
  for (int x = lastX; x >= 0; --x) {
    expectedCells.emplace_back(x, 1, 0);
  }
  const FlexMazeIdx end(lastX, 1, 0);
  const std::vector<FlexMazeIdx> expectedPath{end, {0, 1, 0}, source};
  if (connected != expectedCells || path != expectedPath || !(lower == source) || !(upper == end)) {
    std::cerr << "Traceback changed connected cells, path vertices or bounds\n";
    return 1;
  }
  return 0;
}
