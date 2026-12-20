#include "dr/FlexDR.h"

#include <climits>
#include <iostream>
#include <stdexcept>

using namespace fr;

class GridProbe : public FlexGridGraph {
 public:
  explicit GridProbe(frDesign& design) : FlexGridGraph(&design, nullptr) {}

  void initTracks(bool initial) {
    frTrackPattern track;
    using Axis = std::map<frCoord, std::map<frLayerNum, frTrackPattern*>>;
    const Axis x{{0, {{4, &track}}}, {100, {{4, nullptr}}}, {150, {{4, &track}}}, {200, {}}};
    const Axis y{{0, {{2, &track}}}, {100, {{2, nullptr}}}, {200, {}}};
    const std::map<frLayerNum, frPrefRoutingDirEnum> z{
        {2, frcHorzPrefRoutingDir}, {4, frcVertPrefRoutingDir}};
    initGrids(x, y, z, false);
    initEdges(x, y, z, frBox(0, 0, 200, 200), initial);
  }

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

void checkRoutingEdges() {
  frDesign design;
  auto* tech = design.getTech();
  for (int i = 0; i <= 4; ++i) {
    auto layer = std::make_unique<frLayer>(i, std::to_string(i));
    layer->setPitch(100);
    tech->addLayer(layer);
  }
  GridProbe grid(design);
  grid.initTracks(false);
  require(grid.hasEdge(0, 0, 0, frDirEnum::E) && !grid.hasGridCostE(0, 0, 0), "horizontal track");
  require(grid.hasEdge(0, 0, 1, frDirEnum::N) && !grid.hasGridCostN(0, 0, 1), "vertical track");
  require(grid.hasEdge(0, 1, 0, frDirEnum::E) && grid.hasGridCostE(0, 1, 0), "off-grid planar cost");
  require(!grid.hasEdge(0, 2, 0, frDirEnum::E), "missing horizontal track");
  require(grid.hasEdge(1, 0, 0, frDirEnum::U) && grid.hasGridCostU(1, 0, 0), "off-grid via cost");
  require(grid.hasEdge(0, 0, 1, frDirEnum::E) && grid.hasGridCostE(0, 0, 1), "top-layer fallback");
  require(grid.hasEdge(0, 0, 0, frDirEnum::N) && grid.hasGridCostN(0, 0, 0), "nonpreferred cost");

  grid.addDRCCostPlanar(1, 1, 0);
  grid.addMarkerCostVia(1, 1, 0);
  grid.addShapeCostVia(1, 1, 0);
  require(grid.hasDRCCost(0, 1, 0, frDirEnum::E) && grid.hasDRCCost(1, 2, 0, frDirEnum::S)
          && !grid.hasDRCCost(1, 1, 0, frDirEnum::E), "planar cost belongs to destination");
  require(grid.hasMarkerCost(1, 1, 1, frDirEnum::D) && grid.hasShapeCost(1, 1, 0, frDirEnum::U),
          "via cost belongs to lower endpoint");
  grid.setOverrideShapeCostVia(1, 1, 0);
  require(!grid.hasShapeCost(1, 1, 1, frDirEnum::D) && grid.hasMarkerCost(1, 1, 0, frDirEnum::U),
          "shape override must preserve marker penalty");

  frLef58RightWayOnGridOnlyConstraint onGrid;
  tech->getLayer(2)->setLef58RightWayOnGridOnlyConstraint(&onGrid);
  grid.initTracks(true);
  require(!grid.hasEdge(0, 1, 0, frDirEnum::U) && !grid.hasEdge(0, 1, 0, frDirEnum::E),
          "on-grid constraint at lower endpoint");
  require(grid.hasEdge(2, 0, 1, frDirEnum::N) && !grid.hasEdge(3, 0, 1, frDirEnum::N),
          "vertical track selection on a non-square grid");
  tech->getLayer(2)->setLef58RightWayOnGridOnlyConstraint(nullptr);
  tech->getLayer(4)->setLef58RightWayOnGridOnlyConstraint(&onGrid);
  grid.initTracks(true);
  require(!grid.hasEdge(1, 0, 0, frDirEnum::U) && !grid.hasEdge(1, 0, 1, frDirEnum::N),
          "on-grid constraint at upper endpoint");
  tech->setProcessNode("GF14_13M_3Mx_2Cx_4Kx_2Hx_2Gx_LB");
  grid.initTracks(true);
  require(!grid.hasEdge(0, 0, 0, frDirEnum::E) && grid.hasEdge(0, 0, 0, frDirEnum::U),
          "via allowed below bottom planar layer");
  require(!grid.hasEdge(0, 0, 1, frDirEnum::E), "nonpreferred disabled");
  tech->getLayer(4)->setLef58RightWayOnGridOnlyConstraint(nullptr);
}

int main() {
  checkRoutingEdges();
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
