"""The CI axiom audit must reject incomplete or unexpected proof dependencies."""

import unittest

from verify import REQUIRED_REPORTS, audit_axioms


class AxiomAuditTests(unittest.TestCase):
    def test_accept_standard_axioms_and_axiom_free_proof(self):
        audit_axioms("'QuantizationProof.core' does not depend on any axioms\n"
                     "'QuantizationProof.concrete' depends on axioms: [propext,\n"
                     " Classical.choice, Quot.sound]\n", ['core', 'concrete'])

    def test_reject_sorry_and_custom_axioms(self):
        for dependency in ('sorryAx', 'unproved_hardware_assumption'):
            with self.subTest(dependency=dependency), self.assertRaises(AssertionError):
                audit_axioms(f"'QuantizationProof.core' depends on axioms: [propext, {dependency}]",
                             ['core'])

    def test_missing_report_does_not_silently_pass(self):
        with self.assertRaises(AssertionError):
            audit_axioms('', ['core'])

    def test_abstract_theorems_require_empty_axiom_sets(self):
        for name in ('correct_iff_fake', 'quantizer_interval_enclosure',
                     'quantizer_interval_certificate'):
            with self.subTest(name=name), self.assertRaises(AssertionError):
                audit_axioms(f"'QuantizationProof.{name}' depends on axioms: [Classical.choice]",
                             [name])

    def test_article_results_must_still_report_their_axioms(self):
        for missing in ('Affine.decoded_difference', 'error_decomposition'):
            reports = [f"'QuantizationProof.{name}' does not depend on any axioms"
                       for name in REQUIRED_REPORTS if name != missing]
            with self.subTest(missing=missing), self.assertRaisesRegex(AssertionError, missing):
                audit_axioms('\n'.join(reports))


if __name__ == '__main__':
    unittest.main()
