#include "frDesign.h"
#include "io/io.h"

#include <iostream>

namespace {
class SpacingParser : public fr::io::Parser {
 public:
  using Parser::Parser;

  auto parse(const std::string& property) {
    fr::frLayer layer;
    getLef58Spacing(this, &layer, property);
    return layer.getLef58SpacingEndOfLineConstraints();
  }
};
}  // namespace

int main() {
  fr::frDesign design;
  design.getTech()->setDBUPerUU(1000);
  SpacingParser parser(&design);
  const auto rules = parser.parse(
      "SPACING 0.1 ENDOFLINE 0.2 EXACTWIDTH WRONGDIRSPACING 0.35 "
      "OPPOSITEWIDTH 0.25 WITHIN 0.4 0.45 SAMEMASK "
      "ENDTOEND 0.5 0.51 0.52 EXTENSION 0.53 0.54 OTHERENDWIDTH 0.55 "
      "MAXLENGTH 0.6 TWOSIDES PARALLELEDGE SUBTRACTEOLWIDTH 0.7 WITHIN 0.8 "
      "PRL 0.9 MINLENGTH 1.1 TWOEDGES SAMEMETAL NONEOLCORNERONLY PARALLELSAMEMASK ;");
  if (rules.size() != 1 || !rules.front() || !rules.front()->hasWithinConstraint()) {
    std::cerr << "Missing ENDOFLINE rule\n";
    return 1;
  }

  const auto& rule = rules.front();
  bool failed = false;
  if (rule->getEolSpace() != 100 || rule->getEolWidth() != 200 || !rule->hasExactWidth()
      || !rule->hasWrongDirSpacing() || rule->getWrongDirSpace() != 350) {
    std::cerr << "Expected WRONGDIRSPACING 350 DBU, got " << rule->getWrongDirSpace() << '\n';
    failed = true;
  }

  const auto within = rule->getWithinConstraint();
  const auto end = within->getEndToEndConstraint();
  const auto length = within->getMaxMinLengthConstraint();
  const auto edge = within->getParallelEdgeConstraint();
  if (within->getOppositeWidth() != 250 || within->getEolWithin() != 400
      || within->getWrongDirWithin() != 450 || !within->hasSameMask()
      || !end || end->getEndToEndSpace() != 500 || end->getOneCutSpace() != 510
      || end->getTwoCutSpace() != 520 || end->getExtension() != 530
      || end->getWrongDirExtension() != 540 || end->getOtherEndWidth() != 550
      || !length || !length->isMaxLength() || length->getLength() != 600
      || !edge || !edge->hasSubtractEolWidth() || edge->getParSpace() != 700
      || edge->getParWithin() != 800 || edge->getPrl() != 900 || edge->getMinLength() != 1100
      || !edge->hasTwoEdges() || !edge->hasSameMetal() || !edge->hasNonEolCornerOnly()
      || !edge->hasParallelSameMask()) {
    std::cerr << "Incorrect nested ENDOFLINE clauses\n";
    failed = true;
  }

  const auto implicit = parser.parse(
      "SPACING 0.1 ENDOFLINE 0.2 WITHIN 0.3 ENDTOEND 0.4 EXTENSION 0.5 OTHERENDWIDTH 0.6 ;");
  if (implicit.size() != 1 || !implicit.front()->hasWithinConstraint()) {
    return 1;
  }
  const auto defaultEnd = implicit.front()->getWithinConstraint()->getEndToEndConstraint();
  if (!defaultEnd || defaultEnd->getWrongDirExtension() != 500 || defaultEnd->getOtherEndWidth() != 600) {
    std::cerr << "OTHERENDWIDTH must not consume the default extension\n";
    failed = true;
  }

  const auto mixed = parser.parse(
      "SPACING 0.1 ENDOFLINE 0.2 TONOTCHLENGTH 0.3 ; "
      "SPACING 0.2 ENDOFLINE 0.3 WITHIN 0.4 ; "
      "SPACING 0.3 ENDOFLINE 0.4 WITHIN 0.5 ENCLOSECUT ;");
  if (mixed.size() != 1 || mixed.front()->getEolSpace() != 200) {
    std::cerr << "Unsupported clauses must only skip their own rule\n";
    failed = true;
  }
  return failed ? 1 : 0;
}
