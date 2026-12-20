#include "dr/FlexDR.h"
#include "io/ReferenceDef.h"

#include <algorithm>
#include <iostream>
#include <limits>

using namespace fr;

namespace {

class BoundaryRouter : public FlexDR {
public:
  using FlexDR::FlexDR;
  using FlexDR::initGCell2BoundaryPin;
  using FlexDR::initDR_mergeBoundaryPin;
  using FlexDR::removeGCell2BoundaryPin;
};

bool checkBoundaryPins() {
  frDesign design;
  RouterConfig config;
  io::ReferenceDef reference("unused.def", "unused-output.def");
  auto block = std::make_unique<frBlock>();
  block->getBoundaries().emplace_back();
  block->getBoundaries().back().setPoints({{0, 0}, {40, 0}, {40, 40}, {0, 40}});
  auto& patterns = block->getGCellPatterns();
  patterns.resize(2);
  for (auto& pattern : patterns) {
    pattern.setStartCoord(0);
    pattern.setCount(4);
    pattern.setSpacing(10);
  }
  auto owner = std::make_unique<frNet>("boundary");
  auto* net = owner.get();
  auto guide = std::make_unique<frGuide>();
  auto add = [&](frPoint begin, frPoint end, frLayerNum layer) {
    auto path = std::make_unique<frPathSeg>();
    path->setPoints(begin, end);
    path->setLayerNum(layer);
    std::unique_ptr<frConnFig> figure = std::move(path);
    guide->addRoute(figure);
  };
  add({5, 5}, {20, 5}, 2);
  add({5, 5}, {20, 5}, 2);  // duplicate crossing
  add({5, 5}, {20, 5}, 4);  // same point, different layer
  add({5, 5}, {5, 35}, 3);
  add({10, 7}, {18, 7}, 2); // start at the boundary
  add({9, 9}, {10, 9}, 2);  // dummy segment
  net->addGuide(guide);
  block->addNet(owner);
  design.setTopBlock(block);
  BoundaryRouter router(&design, reference, config);
  router.initGCell2BoundaryPin();
  auto tile = router.initDR_mergeBoundaryPin(0, 0, 2, {0, 0, 20, 20});
  auto cell = router.initDR_mergeBoundaryPin(1, 0, 1, {10, 0, 20, 10});
  router.removeGCell2BoundaryPin();
  using Pins = std::set<std::pair<frPoint, frLayerNum>>;
  return tile.size() == 1 && tile.at(net) == Pins{{{20, 5}, 2}, {{20, 5}, 4}, {{5, 20}, 3}}
         && cell.size() == 1 && cell.at(net) == Pins{{{10, 5}, 2}, {{10, 5}, 4}, {{20, 5}, 2}, {{20, 5}, 4}};
}

class TestWorker : public FlexDRWorker {
public:
  using FlexDRWorker::FlexDRWorker;
  using FlexDRWorker::mazeIterInit_sortRerouteNets;
};

} // namespace

int main() {
  if (!checkBoundaryPins()) {
    std::cerr << "Incorrect boundary pins after merging GCells\n";
    return 1;
  }
  frDesign design;
  RouterConfig config;
  io::ReferenceDef reference("unused.def", "unused-output.def");
  FlexDR router(&design, reference, config);
  TestWorker worker(&router);
  worker.setFixMode(0);

  drNet small, medium, halfSpan, fullSpan;
  const auto low = std::numeric_limits<frCoord>::min();
  const auto high = std::numeric_limits<frCoord>::max();
  small.setPinBox(frBox(0, 0, 1, 1));
  medium.setPinBox(frBox(0, 0, 65536, 65536));
  halfSpan.setPinBox(frBox(low, low, high, 1));
  fullSpan.setPinBox(frBox(low, low, high, high));

  // All pin counts tie. IDs in descending area order expose area truncation.
  const std::vector<drNet*> expected{&small, &medium, &halfSpan, &fullSpan};
  int id = 4;
  for (auto* net : expected) {
    net->setNumPinsIn(2);
    net->setId(id--);
  }
  drNet sameArea, empty;
  sameArea.setNumPinsIn(2);
  sameArea.setId(5);
  sameArea.setPinBox(frBox(-1, -1, 0, 0));
  empty.setNumPinsIn(2);
  empty.setId(6);
  empty.setPinBox(frBox(low, 0, high, 0));
  const std::vector<drNet*> ordered{&empty, &small, &sameArea, &medium, &halfSpan, &fullSpan};
  auto nets = ordered;
  std::reverse(nets.begin(), nets.end());
  worker.mazeIterInit_sortRerouteNets(0, nets);
  if (nets != ordered) {
    std::cerr << "Reroute density order lost the pin-box area tie-break\n";
    return 1;
  }
  worker.setFixMode(3);
  for (auto *net : nets) {
    net->resetMarkerDist();
  }
  fullSpan.updateMarkerDist(0);
  std::reverse(nets.begin(), nets.end());
  worker.mazeIterInit_sortRerouteNets(0, nets);
  auto byDistance = ordered;
  std::rotate(byDistance.begin(), byDistance.end() - 1, byDistance.end());
  if (nets != byDistance) {
    std::cerr << "Marker distance must precede pin density and ID\n";
    return 1;
  }
}
