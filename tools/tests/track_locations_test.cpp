#include "ta/FlexTA.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace fr;

struct TrackBlock : frBlock {
  TrackBlock() {
    trackPatterns.resize(3);
    // Overlapping patterns, an orthogonal pattern and a cut layer.
    trackPatterns[0].push_back(std::make_unique<frTrackPattern>(false, 10, 5, 5, 0));
    trackPatterns[0].push_back(std::make_unique<frTrackPattern>(false, 0, 5, 10, 0));
    trackPatterns[0].push_back(std::make_unique<frTrackPattern>(true, 11, 1, 10, 0));
    trackPatterns[1].push_back(std::make_unique<frTrackPattern>(false, 12, 1, 10, 1));
    trackPatterns[2].push_back(std::make_unique<frTrackPattern>(true, -5, 6, 5, 2));
  }
};

struct TrackWorker : FlexTAWorker {
  using FlexTAWorker::FlexTAWorker;
  using FlexTAWorker::initTracks;
};
} // namespace

int main() {
  using namespace fr;
  frDesign design;
  std::unique_ptr<frBlock> block = std::make_unique<TrackBlock>();
  design.setTopBlock(block);
  for (int i = 0; i < 3; ++i) {
    auto layer = std::make_unique<frLayer>(i, std::to_string(i));
    layer->setType(i == 1 ? frLayerTypeEnum::CUT : frLayerTypeEnum::ROUTING);
    layer->setDir(i == 2 ? frcVertPrefRoutingDir : frcHorzPrefRoutingDir);
    design.getTech()->addLayer(layer);
  }
  TrackWorker worker(&design, 0);
  worker.setRouteBox({-2, 10, 15, 30});
  worker.setDir(frcHorzPrefRoutingDir);
  worker.initTracks();
  if (worker.getTrackLocs(0) != std::vector<frCoord>{10, 15, 20, 25}
      || !worker.getTrackLocs(1).empty() || !worker.getTrackLocs(2).empty()) {
    throw std::runtime_error("horizontal tracks must be sorted, unique and inside [10, 30)");
  }
  worker.setDir(frcVertPrefRoutingDir);
  worker.initTracks();
  if (!worker.getTrackLocs(0).empty() || !worker.getTrackLocs(1).empty()
      || worker.getTrackLocs(2) != std::vector<frCoord>{0, 5, 10}) {
    throw std::runtime_error("vertical pass must discard previous tracks and exclude the upper edge");
  }
}
