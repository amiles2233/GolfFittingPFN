# TabPFN license notes

**Status: preliminary. The license text itself has not been read.** Nothing here is a basis for
adding TabPFN as a dependency. Phase 6 replaces this page with a reading of the actual LICENSE
files, pinned to a package version and a weights revision.

Our use: research only, as a comparison arm. Core code never imports TabPFN.

## What a search on 2026-12-21 reported

These are secondary descriptions (technical report, model card, encyclopedia entry), not the
license.

- The TabPFN-2.5 technical report says the model is released under a "TABPFN-2.5 License v1.0",
  described as permissive for research and internal evaluation, with a separate commercial
  enterprise license for production use.
  https://arxiv.org/pdf/2511.08667
- The Hugging Face model card for the 2.5 weights names the license `tabpfn-2.5-license-v1.1`.
  The report and the card disagree on the version number; the LICENSE file in that repository
  governs.
  https://huggingface.co/Prior-Labs/tabpfn_2_5
- Wikipedia states that the code is under Apache 2.0 and that weights for 2.5 and later are
  licensed separately under non-commercial terms. Unverified.
  https://en.wikipedia.org/wiki/TabPFN

## To do in Phase 6

1. Read the LICENSE in the `tabpfn` package repository for the version we would install.
2. Read the LICENSE attached to the specific weights we would fine-tune.
3. Record: whether fine-tuning is permitted, whether fine-tuned weights are a derivative under the
   same terms, whether publishing results is permitted, any attribution requirement.
4. Check whether an earlier release with more permissive weights is adequate for the comparison.
