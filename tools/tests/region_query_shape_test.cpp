// Link to flexroutelib built from the revision under test.
#include "frDesign.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using namespace fr;

// For a horizontal 20-DBU path, the default segment style has zero end
// extensions. A width of 4 DBU covers the inclusive interval [y-2, y+2].
struct ExpectedSegment {
  frPathSeg* shape;
  int x, y;
  frLayerNum layer;
};

ExpectedSegment add(frNet& net, int x, int y, frLayerNum layer, frRegionQuery* index = nullptr) {
  auto path = std::make_unique<frPathSeg>();
  auto* shape = path.get();
  frSegStyle style;
  style.setWidth(4);
  shape->setStyle(style);
  shape->setLayerNum(layer);
  shape->setPoints({x, y}, {x + 20, y});
  if (index) {
    index->addRoutedSegment(net, std::move(path));
  } else {
    std::unique_ptr<frShape> owner(std::move(path));
    net.addShape(owner);
  }
  if (path || shape->getNet() != &net) {
    std::cerr << "Failed to transfer segment ownership to net\n";
    std::exit(1);
  }
  return {shape, x, y, layer};
}

void check(frRegionQuery& index, const std::vector<ExpectedSegment>& segments) {
  const frBox probes[] = {{-100, -100, 200, 200}, {20, -2, 20, -2},
                          {21, -2, 21, 2}, {-1, 0, 0, 2}, {4, 8, 17, 11}};
  for (const auto& box : probes) {
    for (frLayerNum layer = 0; layer < 4; ++layer) {
      std::vector<frBlockObject*> hits;
      index.queryDRObj(box, layer, hits);
      size_t expected = 0;
      for (const auto& seg : segments) {
        if (seg.layer == layer && seg.x <= box.right() && seg.x + 20 >= box.left() &&
            seg.y - 2 <= box.top() && seg.y + 2 >= box.bottom()) {
          ++expected;
          if (std::count(hits.begin(), hits.end(), seg.shape) != 1) {
            std::cerr << "Missing or duplicate segment on layer " << layer << '\n';
            std::exit(1);
          }
        }
      }
      if (hits.size() != expected) {
        std::cerr << "Unexpected indexed segment on layer " << layer << '\n';
        std::exit(1);
      }
    }
  }
}

} // namespace

int main() {
  using namespace fr;
  frDesign design;
  auto block = std::make_unique<frBlock>();
  frNet detached("signal");
  detached.setModified(true);
  frNet moved(std::move(detached));
  if (!moved.isModified() || moved.getName() != "signal") {
    std::cerr << "Move construction lost the detached net's name or modification flag\n";
    return 1;
  }
  moved.setModified(false);
  auto owner = std::make_unique<frNet>("temporary");
  owner->setModified(true);
  *owner = std::move(moved);
  if (owner->isModified() || owner->getName() != "signal") {
    std::cerr << "Move assignment lost the detached net's name or modification flag\n";
    return 1;
  }
  auto& net = *owner;
  block->addNet(owner);
  design.setTopBlock(block);
  auto& index = *design.getRegionQuery();
  std::vector<ExpectedSegment> segments{add(net, 0, 0, 1), add(net, 0, 0, 1), add(net, 0, 0, 3)};
  index.initDRObj(4);
  check(index, segments);
  for (int i = 0; i < 64; ++i) {
    segments.push_back(add(net, 0, 0, 1, &index));
    auto& last = segments.back();
    check(index, segments);
    index.removeDRObj(last.shape);
    last.layer = 3;
    last.x = -10;
    last.y = 10;
    last.shape->setLayerNum(last.layer);
    last.shape->setPoints({last.x, last.y}, {last.x + 20, last.y});
    index.addDRObj(last.shape);
    check(index, segments);
    // Extending the start cap moves the left edge 6 DBU beyond the endpoint.
    frSegStyle extended;
    last.shape->getStyle(extended);
    extended.setBeginStyle(frEndStyle(frcExtendEndStyle), 6);
    index.updateRoutedSegment(*last.shape, {40, 10}, {60, 10}, &extended);
    for (const int x : {-10, 33, 34, 60, 61}) {
      std::vector<frBlockObject*> hits;
      index.queryDRObj({x, 10, x, 10}, last.layer, hits);
      const bool inside = x >= 34 && x <= 60;
      if (std::count(hits.begin(), hits.end(), last.shape) != (inside ? 1 : 0)) {
        std::cerr << "Updated segment has a stale endpoint or cap in the index\n";
        return 1;
      }
    }
    index.updateRoutedSegment(*last.shape, {50, 10}, {70, 10});
    std::vector<frBlockObject*> retainedCap;
    index.queryDRObj({44, 10, 44, 10}, last.layer, retainedCap);
    if (std::count(retainedCap.begin(), retainedCap.end(), last.shape) != 1) {
      std::cerr << "Endpoint-only update changed the stored cap style\n";
      return 1;
    }
    index.removeRoutedSegment(*last.shape);
    segments.pop_back();
    check(index, segments);
  }
  try {
    add(net, 0, 0, 4, &index);
    std::cerr << "Out-of-range layer accepted\n";
    return 1;
  } catch (const std::out_of_range&) {
    if (net.getShapes().size() != segments.size()) {
      std::cerr << "Failed insertion left an unindexed segment on the net\n";
      return 1;
    }
  }
  index.initDRObj(4);
  check(index, segments);
}
