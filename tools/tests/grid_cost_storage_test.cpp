#include "dr/FlexDR.h"

#include <climits>
#include <iostream>
#include <stdexcept>

using namespace fr;

class GridProbe : public FlexGridGraph {
 public:
  explicit GridProbe(frDesign& design) : FlexGridGraph(&design, nullptr) {}

  void initGrid() {
    const std::map<frCoord, std::map<frLayerNum, frTrackPattern*>> x{{0, {}}, {100, {}}, {200, {}}};
    const std::map<frCoord, std::map<frLayerNum, frTrackPattern*>> y{{0, {}}, {100, {}}};
    const std::map<frLayerNum, frPrefRoutingDirEnum> z{{0, frPrefRoutingDirEnum::frcHorzPrefRoutingDir}};
    initGrids(x, y, z, false);
  }
};

void require(bool result, const char* message) {
  if (!result) throw std::runtime_error(message);
}

int main() {
  frDesign design;
  auto layer = std::make_unique<frLayer>(0, "metal1");
  layer->setType(frLayerTypeEnum::ROUTING);
  layer->setPitch(100);
  design.getTech()->addLayer(layer);
  GridProbe grid(design);
  for (int repetition = 0; repetition < 2; ++repetition) {
    grid.initGrid();
    require(grid.getAStarCost(2, 1, 0) == UINT_MAX, "fresh grid must be clear");
    #pragma omp parallel for num_threads(2)
    for (int y = 0; y < 2; ++y) {
      for (int x = 0; x < 3; ++x)
        grid.setAStarCost(x, y, 0, 900 + x + y * 3);
    }
    require(grid.getAStarCost(0, 0, 0) == 900, "first point retains its cost");
    require(grid.getAStarCost(2, 1, 0) == 905, "last point retains its cost");
    require(grid.hasAStarCost(2, 1, 0), "stored cost must be present");
    grid.resetStatus();
    require(!grid.hasAStarCost(2, 1, 0), "reset must restore sentinel");
    grid.cleanup();
  }
  std::cout << "passes init, six disjoint cell writes, read, reset, cleanup and reinit\n";
}
