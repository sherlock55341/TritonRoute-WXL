// Link with flexroutelib, using the headers from the same build.
#include "frDesign.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <random>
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

struct ExpectedFigure {
  frBlockObject* figure;
  frBox bounds;
  frLayerNum layer;
};

void checkWindow(frRegionQuery& index, const std::vector<ExpectedFigure>& live,
                 const frBox& window, frLayerNum layer) {
  std::vector<frBlockObject*> hits;
  index.queryDRObj(window, layer, hits);
  size_t count = 0;
  for (const auto& figure : live) {
    const auto& box = figure.bounds;
    if (figure.layer == layer && box.left() <= window.right() && box.right() >= window.left() &&
        box.bottom() <= window.top() && box.top() >= window.bottom()) {
      ++count;
      require(std::count(hits.begin(), hits.end(), figure.figure) == 1,
              "Lost or duplicated a live figure in a window query");
    }
  }
  require(hits.size() == count, "Window query returned a stale or unexpected figure");
}

void stressIndex(frRegionQuery& index, frNet& net, frViaDef& def) {
  std::mt19937 random(413);
  std::uniform_int_distribution<int> coordinate(-40, 40);
  std::vector<ExpectedFigure> live;
  for (int step = 0; step < 2000; ++step) {
    const int x = coordinate(random);
    const int y = coordinate(random);
    if (live.empty() || random() % 2 == 0) {
      if (random() % 2 == 0) {
        auto via = std::make_unique<frVia>(&def);
        via->setOrigin({x, y});
        live.push_back({via.get(), {x - 7, y - 2, x + 7, y + 2}, 2});
        index.addRoutedVia(net, std::move(via));
      } else {
        auto path = std::make_unique<frPathSeg>();
        frSegStyle style;
        style.setWidth(4);
        path->setStyle(style);
        path->setLayerNum(1);
        path->setPoints({x, y}, {x + 12, y});
        live.push_back({path.get(), {x, y - 2, x + 12, y + 2}, 1});
        index.addRoutedSegment(net, std::move(path));
      }
    } else {
      auto it = live.begin() + random() % live.size();
      if (it->layer == 1) {
        index.removeRoutedSegment(*static_cast<frPathSeg*>(it->figure));
      } else {
        index.removeRoutedVia(*static_cast<frVia*>(it->figure));
      }
      live.erase(it);
    }
    if (step % 97 == 0) {
      index.initDRObj(4);
    }
    for (int layer = 0; layer < 4; ++layer) {
      checkWindow(index, live, {-60, -60, 60, 60}, layer);
      checkWindow(index, live, {x, y, x + 8, y + 5}, layer);
    }
  }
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
    std::vector<frGuide*> acrossLayers{nullptr};
    index.queryGuide({i, 5, i + 4, 8}, acrossLayers);
    require(acrossLayers == std::vector<frGuide*>{nullptr, gp, gp, gp},
            "Guide query must append one hit per indexed layer");
    index.clearGuides();
    net.clearGuides();
    std::vector<frGuide*> hits;
    index.queryGuide({-10, -10, 100, 100}, hits);
    require(hits.empty(), "Guide index retained destroyed guide");
  }

  // DR indexes one bounding box per via, including multi-cut vias.
  frViaDef multiCutDef("multiCutVia");
  auto wideCut = rectangle(2, {-2, -2, 2, 2});
  auto narrowCut = rectangle(2, {-1, -1, 1, 1});
  multiCutDef.addCutFig(wideCut);
  multiCutDef.addCutFig(narrowCut);
  auto multiCutVia = std::make_unique<frVia>(&multiCutDef);
  multiCutVia->setOrigin({0, 0});
  auto* multiCutPtr = multiCutVia.get();
  index.addRoutedVia(net, std::move(multiCutVia));

  auto second = std::make_unique<frVia>(&def);
  second->setOrigin({1, 1});
  auto* secondPtr = second.get();
  index.addRoutedVia(net, std::move(second));

  const frBox probe(-1, -1, 1, 1);
  std::vector<rq_rptr_value_t<frBlockObject>> indexedHits;
  index.queryDRObj(probe, 2, indexedHits);
  std::vector<frBlockObject*> projectedHits{&net};
  index.queryDRObj(probe, 2, projectedHits);
  require(projectedHits.size() == indexedHits.size() + 1 && projectedHits.front() == &net,
          "Layer pointer query must append to existing output");
  for (size_t i = 0; i < indexedHits.size(); ++i) {
    require(projectedHits[i + 1] == indexedHits[i].second,
            "Layer pointer query changed R-tree result order");
  }
  require(std::count(projectedHits.begin() + 1, projectedHits.end(), multiCutPtr) == 1,
          "DR pointer query must return one entry per via");

  std::vector<frBlockObject*> allLayerHits{&net};
  index.queryDRObj(probe, allLayerHits);
  require(allLayerHits.size() == projectedHits.size() && allLayerHits.front() == &net,
          "All-layer pointer query must append each layer's hits");
  std::vector<frBlockObject*> expectedAllLayerHits{&net};
  for (frLayerNum layer = 0; layer < 4; ++layer) {
    std::vector<rq_rptr_value_t<frBlockObject>> layerHits;
    index.queryDRObj(probe, layer, layerHits);
    for (const auto& hit : layerHits) {
      expectedAllLayerHits.push_back(hit.second);
    }
  }
  require(allLayerHits == expectedAllLayerHits,
          "All-layer pointer query changed per-layer result order or multiplicity");
  index.removeRoutedVia(*secondPtr);
  index.removeRoutedVia(*multiCutPtr);
  stressIndex(index, net, def);
}
