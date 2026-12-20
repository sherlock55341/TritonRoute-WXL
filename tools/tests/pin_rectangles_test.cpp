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

bool hasValidEdgeRings(const gcPin& pin, bool fixed) {
  const auto* polygon = pin.getPolygon();
  const auto& rings = pin.getPolygonEdges();
  if (rings.size() != 1 + polygon->size_holes() || rings.empty()) {
    return false;
  }
  auto ringIt = rings.begin();
  const auto checkRing = [fixed](const auto& points, const auto& edges) {
    if (points.size() != edges.size() || edges.size() < 4) {
      return false;
    }
    auto point = points.begin();
    for (size_t i = 0; i < edges.size(); ++i, ++point) {
      const auto* previous = edges[(i + edges.size() - 1) % edges.size()].get();
      const auto* current = edges[i].get();
      const auto* next = edges[(i + 1) % edges.size()].get();
      if (current->low() != *point || current->isFixed() != fixed
          || current->getPrevEdge() != previous || current->getNextEdge() != next
          || current->high() != next->low()
          || current->getLowCorner() == nullptr || current->getHighCorner() == nullptr
          || current->getHighCorner() != next->getLowCorner()
          || current->getLowCorner()->getPrevEdge() != previous
          || current->getLowCorner()->getNextEdge() != current
          || current->getLowCorner()->getNextCorner() != current->getHighCorner()
          || current->getHighCorner()->getPrevCorner() != current->getLowCorner()) {
        return false;
      }
    }
    return true;
  };

  if (!checkRing(*polygon, *ringIt++)) {
    return false;
  }
  for (auto hole = polygon->begin_holes(); hole != polygon->end_holes(); ++hole) {
    if (ringIt == rings.end() || !checkRing(*hole, *ringIt++)) {
      return false;
    }
  }
  return ringIt == rings.end();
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
      if (!matchesDecomposition(*pin, fixed) || !hasValidEdgeRings(*pin, fixed)) {
        std::cerr << "Incorrect geometry for pin " << pin->getId() << '\n';
        return 1;
      }
    }
  }
}
