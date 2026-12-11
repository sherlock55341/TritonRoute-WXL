// Link with flexroutelib, using the headers from the same build.
#include "frDesign.h"

#include <cstdlib>
#include <iostream>
#include <memory>
#include <vector>

using namespace fr;

namespace {

void require(bool condition, const char* failure) {
  if (!condition) {
    std::cerr << failure << '\n';
    std::exit(1);
  }
}

std::unique_ptr<frShape> rectangle(frLayerNum layer, const frBox& box) {
  auto rect = std::make_unique<frRect>();
  rect->setLayerNum(layer);
  rect->setBBox(box);
  return rect;
}

void checkPoint(frRegionQuery& index, int x, int y, frLayerNum layer, frBlockObject* expected) {
  std::vector<frBlockObject*> hits;
  index.queryDRObj({x, y, x, y}, layer, hits);
  require(expected ? hits.size() == 1 && hits.front() == expected : hits.empty(),
          "Unexpected object in detail-routing point query");
}

void checkFigures(frRegionQuery& index, frVia* via, frPatchWire* patch) {
  // The wide lower enclosure extends beyond the cut geometry. All via
  // figures contribute to the bounds, but the stored entry is on the cut.
  checkPoint(index, -17, 9, 2, via);
  checkPoint(index, -17, 9, 1, nullptr);
  checkPoint(index, -17, 9, 3, nullptr);
  checkPoint(index, -18, 9, 2, nullptr);
  checkPoint(index, 20, 31, 3, patch);
  checkPoint(index, 22, 35, 3, patch);
  checkPoint(index, 23, 35, 3, nullptr);
}

} // namespace

int main() {
  frViaDef def("testVia");
  auto bottom = rectangle(1, {-7, -1, 7, 1});
  auto cut = rectangle(2, {-1, -1, 1, 1});
  auto top = rectangle(3, {-2, -2, 2, 2});
  def.addLayer1Fig(bottom);
  def.addCutFig(cut);
  def.addLayer2Fig(top);

  frDesign design;
  auto block = std::make_unique<frBlock>();
  auto owner = std::make_unique<frNet>("signal");
  auto& net = *owner;
  block->addNet(owner);
  design.setTopBlock(block);
  auto& index = *design.getRegionQuery();
  index.initDRObj(4);

  for (int i = 0; i < 16; ++i) {
    auto via = std::make_unique<frVia>(&def);
    via->setOrigin({-10, 10});
    auto patch = std::make_unique<frPatchWire>();
    patch->setOrigin({20, 30});
    patch->setOffsetBox({0, 1, 2, 5});
    patch->setLayerNum(3);
    auto* vp = via.get();
    auto* pp = patch.get();
    index.addRoutedVia(net, std::move(via));
    index.addRoutedPatchWire(net, std::move(patch));
    checkFigures(index, vp, pp);
    index.initDRObj(4);
    checkFigures(index, vp, pp);
    index.removeRoutedVia(*vp);
    index.removeRoutedPatchWire(*pp);
    checkFigures(index, nullptr, nullptr);
    require(net.getVias().empty() && net.getPatchWires().empty(), "Net retained removed figure");

    auto guide = std::make_unique<frGuide>();
    guide->setPoints({i, 5}, {i + 4, 8});
    guide->setBeginLayerNum(1);
    guide->setEndLayerNum(3);
    auto* gp = guide.get();
    net.addGuide(guide);
    index.initGuide(4, 0);
    for (int layer = 0; layer < 4; ++layer) {
      std::vector<frGuide*> hits;
      index.queryGuide({i + 4, 8, i + 4, 8}, layer, hits);
      require(layer == 0 ? hits.empty() : hits.size() == 1 && hits.front() == gp,
              "Incorrect layer span or edge in guide index");
    }
    index.clearGuides();
    net.clearGuides();
    std::vector<frGuide*> hits;
    index.queryGuide({-10, -10, 100, 100}, hits);
    require(hits.empty(), "Guide index retained destroyed guide");
  }
}
