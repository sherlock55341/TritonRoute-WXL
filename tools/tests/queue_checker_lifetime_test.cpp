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
    checkChecker(router, false);
    checkChecker(router, true);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
