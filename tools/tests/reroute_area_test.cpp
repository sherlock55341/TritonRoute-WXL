#include "dr/FlexDR.h"
#include "io/ReferenceDef.h"

#include <algorithm>
#include <iostream>
#include <limits>

using namespace fr;

namespace {

class TestWorker : public FlexDRWorker {
public:
  using FlexDRWorker::FlexDRWorker;
  using FlexDRWorker::mazeIterInit_sortRerouteNets;
};

} // namespace

int main() {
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
  auto nets = expected;
  std::reverse(nets.begin(), nets.end());
  worker.mazeIterInit_sortRerouteNets(0, nets);
  if (nets != expected) {
    std::cerr << "Reroute density order lost the pin-box area tie-break\n";
    return 1;
  }
}
