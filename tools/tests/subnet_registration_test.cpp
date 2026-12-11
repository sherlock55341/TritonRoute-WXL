#include "dr/FlexDR.h"
#include "io/ReferenceDef.h"

#include <cstdlib>
#include <memory>
#include <new>
#include <stdexcept>

namespace {
// Armed only around one subnet registration on the test thread.
thread_local int allocationsUntilFailure = -1;
}

void* operator new(std::size_t size) {
  if (allocationsUntilFailure == 0) throw std::bad_alloc();
  if (allocationsUntilFailure > 0) --allocationsUntilFailure;
  if (void* result = std::malloc(size ? size : 1)) return result;
  throw std::bad_alloc();
}

void operator delete(void* address) noexcept { std::free(address); }
void operator delete(void* address, std::size_t) noexcept { std::free(address); }

namespace {
using namespace fr;

class TestWorker : public FlexDRWorker {
 public:
  using FlexDRWorker::FlexDRWorker;
  using FlexDRWorker::initNet_addNet;
};

void checkRegistration(FlexDR& router, bool existingOwner) {
  frNet owner("owner");
  // A fresh worker per attempt reproduces the same vector capacities.
  for (int failAt = 0; ; ++failAt) {
    TestWorker worker(&router);
    drNet* first = nullptr;
    if (existingOwner) {
      auto previous = std::make_unique<drNet>();
      first = previous.get();
      previous->setFrNet(&owner);
      worker.initNet_addNet(previous);
    }
    const auto previousSize = worker.getNets().size();
    auto pending = std::make_unique<drNet>();
    pending->setFrNet(&owner);
    auto* address = pending.get();
    bool failed = false;
    allocationsUntilFailure = failAt;
    try {
      worker.initNet_addNet(pending);
    } catch (const std::bad_alloc&) {
      failed = true;
    }
    allocationsUntilFailure = -1;

    if (failed) {
      const auto* subnets = worker.getDRNets(&owner);
      if (pending.get() != address || worker.getNets().size() != previousSize ||
          (existingOwner ? (!subnets || subnets->size() != 1 || subnets->front() != first)
                         : subnets != nullptr)) {
        throw std::runtime_error("failed registration changed subnet ownership or lookup");
      }
      worker.initNet_addNet(pending);
    }
    const auto* subnets = worker.getDRNets(&owner);
    if (pending || !subnets || subnets->size() != previousSize + 1 ||
        worker.getNets().size() != subnets->size() || subnets->back() != address ||
        worker.getNets().back().get() != address || (existingOwner && subnets->front() != first)) {
      throw std::runtime_error("subnet registration did not index the owned object exactly once");
    }
    if (!failed) return;
  }
}
} // namespace

int main() {
  fr::frDesign design;
  fr::RouterConfig config;
  fr::io::ReferenceDef reference("unused.def", "unused-output.def");
  fr::FlexDR router(&design, reference, config);
  checkRegistration(router, false);
  checkRegistration(router, true);
}
