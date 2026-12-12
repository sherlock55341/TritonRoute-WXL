#include "gc/FlexGC.h"

#include <iostream>

namespace {
using namespace fr;

class GeometryWorker : public FlexGCWorker {
 public:
  using FlexGCWorker::FlexGCWorker;
  using FlexGCWorker::initNet;
};

bool matchesDecomposition(gcPin& pin, bool fixed) {
  std::vector<gtl::rectangle_data<frCoord>> expected;
  gtl::get_max_rectangles(expected, *pin.getPolygon());
  const auto& actual = pin.getMaxRectangles();
  if (actual.size() != expected.size()) {
    return false;
  }
  for (size_t i = 0; i < expected.size(); ++i) {
    if (!gtl::equivalence(*actual[i], expected[i]) || actual[i]->isFixed() != fixed
        || actual[i]->getPin() != &pin || actual[i]->getNet() != pin.getNet()) {
      return false;
    }
  }
  return true;
}
}  // namespace

int main() {
  fr::frDesign design;
  auto layer = std::make_unique<fr::frLayer>(0, "metal");
  layer->setType(fr::frLayerTypeEnum::ROUTING);
  design.getTech()->addLayer(layer);
  GeometryWorker worker(&design);
  for (bool fixed : {false, true}) {
    fr::gcNet net(1);
    // Separate rectangles, an L, and a four-corner outer ring with a hole.
    net.addRectangle({-20, -3, -10, 5}, 0, fixed);
    net.addPolygon({0, 0, 1, 9}, 0, fixed);
    net.addPolygon({10, 0, 15, 10}, 0, fixed);
    net.addPolygon({15, 0, 20, 5}, 0, fixed);
    net.addPolygon({30, 0, 50, 4}, 0, fixed);
    net.addPolygon({30, 16, 50, 20}, 0, fixed);
    net.addPolygon({30, 4, 34, 16}, 0, fixed);
    net.addPolygon({46, 4, 50, 16}, 0, fixed);
    worker.initNet(&net);
    if (net.getPins(0).size() != 4) {
      return 1;
    }
    for (const auto& pin : net.getPins(0)) {
      if (!matchesDecomposition(*pin, fixed)) {
        std::cerr << "Incorrect maximal rectangles for pin " << pin->getId() << '\n';
        return 1;
      }
    }
  }
}
