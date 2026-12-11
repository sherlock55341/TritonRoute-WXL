#include "dr/FlexDR.h"
#include "gc/FlexGC.h"
#include "io/ReferenceDef.h"

#include <memory>
#include <set>
#include <stdexcept>
#include <vector>

namespace {
using namespace fr;

class ClipWorker : public FlexDRWorker {
 public:
  using FlexDRWorker::FlexDRWorker;
  using FlexDRWorker::endRemoveNets_pathSeg;
  using FlexDRWorker::initNetObjs_pathSeg;
  using FlexDRWorker::initNets_searchRepair;
};

void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}

// Put the wire on the high track edge of a square clip. Initial routing
// excludes this track. Repair includes it.
void checkHighEdge(bool vertical, bool justTouches) {
  frDesign design;
  auto layer = std::make_unique<frLayer>(0, "metal");
  layer->setWidth(10);
  design.getTech()->addLayer(layer);
  auto block = std::make_unique<frBlock>();
  auto owner = std::make_unique<frNet>("net");
  auto& net = *owner;
  block->addNet(owner);
  design.setTopBlock(block);
  auto& index = *design.getRegionQuery();
  index.initDRObj(1);

  auto point = [vertical](int along) {
    return vertical ? frPoint(40, along) : frPoint(along, 40);
  };
  auto path = std::make_unique<frPathSeg>();
  path->setLayerNum(0);
  path->setPoints(point(-20), point(justTouches ? 0 : 60));
  frSegStyle style;
  style.setWidth(4);
  style.setBeginStyle(frcVariableEndStyle, 1);
  style.setEndStyle(frcVariableEndStyle, 2);
  path->setStyle(style);
  auto original = path.get();
  index.addRoutedSegment(net, std::move(path));

  RouterConfig config;
  io::ReferenceDef reference("input.def", "output.def");
  FlexDR router(&design, reference, config);
  ClipWorker worker(&router);
  worker.setRouteBox({0, 0, 40, 40});
  auto checkInput = [&](bool repair) {
    std::set<frNet*, frBlockObjectComp> nets;
    std::map<frNet*, std::vector<std::unique_ptr<drConnFig>>, frBlockObjectComp> route, external;
    worker.initNetObjs_pathSeg(original, nets, route, external);
    require(nets.size() == 1 && *nets.begin() == &net, "input segment lost its net");
    const auto& pieces = (repair ? route : external).at(&net);
    require((repair ? external : route).empty(), "wrong input segment classification");
    const std::vector<int> cuts = repair && !justTouches ? std::vector<int>{-20, 0, 40, 60}
                                                        : std::vector<int>{-20, justTouches ? 0 : 60};
    require(pieces.size() + 1 == cuts.size(), "wrong input piece count");
    for (size_t i = 0; i < pieces.size(); ++i) {
      const auto* piece = static_cast<const drPathSeg*>(pieces[i].get());
      frPoint first, last;
      frSegStyle pieceStyle;
      piece->getPoints(first, last);
      piece->getStyle(pieceStyle);
      require(first == point(cuts[i]) && last == point(cuts[i + 1]), "wrong input piece order");
      const bool atStart = i == 0;
      const bool atEnd = i + 1 == pieces.size();
      require(pieceStyle.getWidth() == 4 &&
              pieceStyle.getBeginStyle() == (atStart ? frcVariableEndStyle : frcExtendEndStyle) &&
              pieceStyle.getEndStyle() == (atEnd ? frcVariableEndStyle : frcExtendEndStyle) &&
              pieceStyle.getBeginExt() == (atStart ? 1 : 5) &&
              pieceStyle.getEndExt() == (atEnd ? 2 : 5), "wrong input endpoint style");
    }
  };
  checkInput(false);
  std::set<std::pair<frPoint, frLayerNum>> boundaries;
  worker.endRemoveNets_pathSeg(original, boundaries);
  require(boundaries.empty() && net.getShapes().size() == 1 &&
          net.getShapes().front().get() == original, "initial routing changed the high edge");

  worker.setDRIter(1);
  checkInput(true);
  worker.endRemoveNets_pathSeg(original, boundaries);
  std::set<std::pair<frPoint, frLayerNum>> expected{{point(0), 0}};
  if (!justTouches) expected.emplace(point(40), 0);
  require(boundaries == expected && net.getShapes().size() == expected.size(),
          "repair boundary points or retained piece count changed");

  for (const auto& shape : net.getShapes()) {
    auto* piece = static_cast<frPathSeg*>(shape.get());
    frPoint begin, end;
    piece->getPoints(begin, end);
    piece->getStyle(style);
    const bool lower = begin == point(-20);
    require((lower && end == point(0)) ||
            (!justTouches && begin == point(40) && end == point(60)), "wrong retained endpoints");
    require(style.getWidth() == 4 && style.getBeginExt() == (lower ? 1 : 5) &&
            style.getEndExt() == (lower && !justTouches ? 5 : 2), "wrong extension length");
    require(style.getBeginStyle() == (lower ? frcVariableEndStyle : frcExtendEndStyle) &&
            style.getEndStyle() == (lower && !justTouches ? frcExtendEndStyle : frcVariableEndStyle),
            "wrong endpoint style");
    const auto probe = point(lower ? -10 : 50);
    std::vector<frBlockObject*> hits;
    index.queryDRObj(frBox(probe, probe), 0, hits);
    require(hits.size() == 1 && hits.front() == piece, "retained piece missing or duplicated in index");
  }
  std::vector<frBlockObject*> interior;
  index.queryDRObj(frBox(point(20), point(20)), 0, interior);
  require(interior.empty(), "old segment remains indexed inside the clip");
}

// Two disconnected tracks of one design net cross both clip boundaries.
void checkRepairSubnets() {
  frDesign design;
  auto layer = std::make_unique<frLayer>(0, "metal");
  layer->setWidth(10);
  design.getTech()->addLayer(layer);
  frNet net("signal");
  RouterConfig config;
  io::ReferenceDef reference("input.def", "output.def");
  FlexDR router(&design, reference, config);
  ClipWorker worker(&router);
  worker.setRouteBox({0, 0, 40, 40});
  worker.setDRIter(1);
  worker.setRipupMode(0);

  std::set<frNet*, frBlockObjectComp> nets;
  std::map<frNet*, std::vector<std::unique_ptr<drConnFig>>, frBlockObjectComp> routes, external;
  std::map<frNet*, std::vector<frRect>, frBlockObjectComp> guides;
  for (int track : {10, 30}) {
    frPathSeg wire;
    wire.addToNet(&net);
    wire.setLayerNum(0);
    wire.setPoints({-20, track}, {60, track});
    frSegStyle style;
    style.setWidth(10);
    style.setBeginStyle(frcExtendEndStyle, 5);
    style.setEndStyle(frcExtendEndStyle, 5);
    wire.setStyle(style);
    worker.initNetObjs_pathSeg(&wire, nets, routes, external);
  }
  worker.initNets_searchRepair(nets, routes, external, guides);
  const auto* subnets = worker.getDRNets(&net);
  require(subnets && subnets->size() == 2, "disconnected tracks must form two subnets");
  auto checkPiece = [](const drNet* owner, const auto& piece, frPoint first, frPoint last) {
    require(piece->typeId() == drcPathSeg && piece->getNet() == owner, "wrong subnet owner");
    frPoint begin, end;
    static_cast<const drPathSeg&>(*piece).getPoints(begin, end);
    require(begin == first && end == last, "wrong subnet geometry or piece order");
  };
  for (size_t i = 0; i < subnets->size(); ++i) {
    const auto* subnet = (*subnets)[i];
    const int track = i == 0 ? 10 : 30;
    const auto& route = subnet->getRouteConnFigs();
    const auto& stubs = subnet->getExtConnFigs();
    require(route.size() == 1 && stubs.size() == 2, "boundary stubs assigned to wrong subnet");
    checkPiece(subnet, route[0], {0, track}, {40, track});
    checkPiece(subnet, stubs[0], {-20, track}, {0, track});
    checkPiece(subnet, stubs[1], {40, track}, {60, track});
  }
}
} // namespace

int main() {
  checkRepairSubnets();
  for (bool vertical : {false, true}) {
    checkHighEdge(vertical, false);
    checkHighEdge(vertical, true);
  }
}
