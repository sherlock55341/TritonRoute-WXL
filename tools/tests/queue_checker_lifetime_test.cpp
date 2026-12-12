#include "gc/FlexGC.h"
#include "dr/FlexDR.h"
#include "io/ReferenceDef.h"

#include <iostream>
#include <stdexcept>

namespace {

using namespace fr;

class QueueWorker : public FlexDRWorker {
 public:
  using FlexDRWorker::FlexDRWorker;
  using FlexDRWorker::route_queue;

  void checkMarkerSelection() {
    frNet clock("clock");
    clock.setType(frNetEnum::frcClockNet);
    frNet signal("signal");
    frNet other("other");
    drNet first, exhausted, last, fallback;
    exhausted.addNumReroutes();
    setMazeEndIter(1);
    owner2nets[&clock] = {&first, &exhausted, &last};
    owner2nets[&signal] = {&fallback};

    std::set<frBlockObject*> victims, aggressors;
    std::vector<RerouteEntry> checks, routes;
    frMarker marker;
    marker.addAggressor(&clock, {});
    marker.addSrc(&clock);
    marker.addSrc(&signal);
    route_queue_update_from_marker(&marker, victims, aggressors, checks, routes);
    if (routes.size() != 2 || routes[0].object != &first || routes[1].object != &last ||
        checks.size() != 1 || checks[0].object != &signal) {
      throw std::runtime_error("marker lost aggressor priority or worker subnet order");
    }

    marker.addSrc(&other);
    route_queue_update_from_marker(&marker, victims, aggressors, checks, routes);
    if (routes.size() != 2 || checks.size() != 2 || checks.back().object != &other) {
      throw std::runtime_error("repeated aggressor must still check new victims");
    }

    first.addNumReroutes();
    last.addNumReroutes();
    route_queue_update_from_marker(&marker, victims, aggressors, checks, routes);
    if (routes.size() != 3 || routes.back().object != &fallback ||
        checks.size() != 3 || checks.back().object != &clock) {
      throw std::runtime_error("exhausted aggressor must fall back to a routable source");
    }
    owner2nets.clear();
  }

  void setSkip(bool skip) {
    skipRouting = skip;
  }
};

void checkChecker(FlexDR& router, bool hasChecker) {
  QueueWorker worker(&router);
  const frBox box(0, 0, 100, 100);
  worker.setRouteBox(box);
  worker.setExtBox(box);
  worker.setDrcBox(box);
  worker.setRipupMode(0);
  worker.setFixMode(9);

  FlexGCWorker checker(router.getDesign(), &worker);
  checker.setExtBox(box);
  checker.setDrcBox(box);
  checker.init();
  if (hasChecker) {
    worker.setGCWorker(&checker);
  }
  auto* expected = hasChecker ? &checker : nullptr;

  worker.setSkip(true);
  worker.route_queue();
  if (worker.getGCWorker() != expected) {
    throw std::runtime_error("skipping the repair queue changed its geometry checker");
  }

  worker.setSkip(false);
  worker.route_queue();
  if (worker.getGCWorker() != expected) {
    throw std::runtime_error(hasChecker
        ? "the repair queue did not restore its previous geometry checker"
        : "the repair queue retained a geometry checker after returning");
  }
  checker.end();
}

}  // namespace

int main() {
  try {
    fr::frDesign design;
    auto block = std::make_unique<fr::frBlock>();
    auto vss = std::make_unique<fr::frNet>("vss");
    auto vdd = std::make_unique<fr::frNet>("vdd");
    block->addFakeSNet(vss);
    block->addFakeSNet(vdd);
    block->setDBUPerUU(1000);
    design.setTopBlock(block);

    auto* tech = design.getTech();
    tech->setDBUPerUU(1000);
    tech->setManufacturingGrid(1);
    auto layer = std::make_unique<fr::frLayer>(0, "Metal1");
    layer->setType(fr::frLayerTypeEnum::ROUTING);
    layer->setDir(fr::frPrefRoutingDirEnum::frcHorzPrefRoutingDir);
    layer->setPitch(100);
    layer->setWidth(50);
    layer->setMinWidth(50);
    tech->addLayer(layer);
    design.getRegionQuery()->init(1, 0);
    design.getRegionQuery()->initDRObj(1);

    const fr::RouterConfig settings;
    fr::io::ReferenceDef reference("unused.def", "unused-output.def");
    fr::FlexDR router(&design, reference, settings);
    QueueWorker(&router).checkMarkerSelection();
    checkChecker(router, false);
    checkChecker(router, true);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
