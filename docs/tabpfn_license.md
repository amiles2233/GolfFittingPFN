# TabPFN license notes

Read on 2026-12-22 from the license files themselves (URLs below). A reading for planning, not legal
advice. Our use: research only, as a comparison arm in a public repository. Core code never
imports TabPFN.

## What we would install

- Package `tabpfn` 10.5.0 (PyPI, released 2026-12-16), Python >= 3.10. It adds scikit-learn,
  lightgbm, skrub, einops, huggingface-hub, safetensors, pydantic-settings and, on Apple silicon,
  mlx to the environment; torch >= 2.5 (we have 2.16).
- Weights are separate files, licensed separately from the code. The package's default is
  TabPFN-3.5 (`tabpfn-v3.5-20260909.safetensors`, 876 MB). The TabPFN-v2 regressor
  (`tabpfn-v2-regressor.ckpt`, 44 MB) can be selected instead.

## Code: Apache License 2.0

https://github.com/PriorLabs/TabPFN/blob/main/LICENSE; PyPI metadata agrees. No field-of-use limit.
Redistributing the code needs the license and its notices; modified files need a notice. Using the
package from our code imposes nothing on our code's own license.

## TabPFN-3.5 weights (the default): TABPFN-3.5 License v1.0, revised 2026-09-09

https://huggingface.co/Prior-Labs/tabpfn_3_5/blob/main/LICENSE. Same terms as the TABPFN-2.5
License v1.1 (https://huggingface.co/Prior-Labs/tabpfn_2_5/blob/main/LICENSE) in the sections
compared.

- **Permitted:** non-commercial testing, evaluation and research, which the license says includes
  internal benchmarking, academic research and experiments on public or private data.
- **Outputs** may be used only for non-commercial purposes: not for commercial decisions, client
  deliverables or paid products. They may not be used to train or distill a model competitive with
  TabPFN.
- **Fine-tuning** is permitted for non-commercial purposes; fine-tuned weights are Derivatives under
  the same terms.
- **Publishing results** is not restricted beyond the non-commercial limit. Publishing weights or
  fine-tuned weights is Distribution: it needs a copy of the license, a fixed attribution notice,
  and a statement that the model was modified. Hosting the model as a service is prohibited.
- **Other terms:** prohibited fields (military, surveillance, biometrics); the licensee indemnifies
  Prior Labs; not available to consumers in the sense of the German Civil Code (BGB §13); Prior Labs
  may terminate at any time on notice, after which copies must be deleted; German law, Berlin
  courts.
- **Who may accept it:** the license is for professional use only. Accepting it confirms that the
  licensee acts "for professional purposes" in the sense of BGB §14, and Prior Labs may ask for
  proof (a business registration, a commercial-register extract or a VAT ID) and terminate if none
  is given. Whether a personal research project qualifies is the licensee's call, not this note's.
- **Download:** the package checks, through its API token, that the account has accepted this
  license at ux.priorlabs.ai before it downloads the weights (confirmed 2026-12-22: a valid token
  without acceptance is refused). The license text the user was shown there (supplied 2026-12-22)
  is the same TABPFN-3.5 License v1.0 of 2026-09-09 summarized here. The Hugging Face repository
  itself is not gated.
- **API use is different:** the license states that customers using TabPFN through Prior Labs' API
  are bound only by Prior Labs' General Terms and Conditions, not by this license. Those terms (read
  2026-12-27, below) govern TabPFN-4, which is API-only at its release.

## TabPFN-v2 regressor weights: Prior Labs License v1.1 (May 2025)

https://huggingface.co/Prior-Labs/TabPFN-v2-reg/blob/main/LICENSE.txt. Apache 2.0 plus one
paragraph. Not gated on Hugging Face (checked through its API, 2026-12-22).

- No non-commercial limit; fine-tuning and derivatives are permitted.
- The added paragraph: whoever distributes or makes available the model, a derivative or a product
  containing the weights must include the license and show "Built with PriorLabs-TabPFN" in its
  documentation. A model trained or distilled from its weights or outputs that is made available
  must have a name starting with "TabPFN". Internal benchmarking without external communication is
  exempt. Publishing comparison results, without the weights, is not clearly covered. To be safe we
  would put the notice in the README if results are published.

## TabPFN-4 through Prior Labs' API: `tabpfn-client` 0.11.6

- **Client code:** Apache License 2.0 (PyPI metadata, Prior Labs GmbH). It pins scikit-learn
  <= 1.9, which conflicts with the `tabpfn` package's 1.10, so it lives in its own uv dependency
  group (`tabpfn-client`), declared as conflicting, with its own environment
  (`UV_PROJECT_ENVIRONMENT=.venv-tabpfn-client`).
- **Terms:** API use falls under Prior Labs' General Terms and Conditions, not the weights licenses
  (stated in the TABPFN-3.5 license), read 2026-12-27 through a summarizing reader, not word for word:
  see the next section. Prior Labs' models page says
  production use or business decisions need a commercial license or API agreement.
- **Data:** the tables are uploaded to Prior Labs' servers. Their security page says customer data
  is never used to train or fine-tune their models, may be stored temporarily for reproducibility
  and caching, and can be deleted on request (https://docs.priorlabs.ai/api/security.md, read
  2026-12-22). This project uploaded simulated sessions only.
- **Cost:** tokens per prediction; standard fits are free. No published formula; the client's
  `estimate_cost` returns the server's quote from table sizes alone, without uploading or charging
  (https://docs.priorlabs.ai/api/metering.md, read 2026-12-22). Quotes matched the meter exactly
  (12,000 tokens for the smallest v4 call). `scripts/phase6_tabpfn.py` quotes every hosted run
  first and refuses to start above `--max-tokens` or above the tokens left that day.
- **Key:** the account's API key (`TABPFN_TOKEN`), kept in the git-ignored `.env`. The same key lets
  the `tabpfn` package check that the account accepted the TABPFN-3.5 license before downloading.

### General Terms and Conditions (status 23 June 2026) and Acceptable Use Policy (January 2025)

https://priorlabs.ai/terms and https://priorlabs.ai/aup.

- **Benchmarking and publishing results:** neither document addresses them. Customers may use results
  freely (8.2). No confidentiality clause was found.
- **Uploaded data:** Prior Labs may use it to develop and improve its models unless the customer objects,
  by a setting or in writing, for future use only (7.4). This differs from the security page's statement
  above that customer data is never used for training. Uploads must not hold personal data (7.1). This
  project has uploaded simulated golfers only; never upload real sessions.
- **Distillation and reverse engineering** are grounds for blocking an account (10.1.1; AUP 1).
- **Who may use it:** business customers only, not consumers (1.2; AUP 2), and proof may be asked for.
  Whether a personal research project qualifies is the account holder's call.
- **Retention:** not stated in either document. The privacy policy was not read.

## Consequences for this project

1. Both options are compatible with a research-only comparison. Nothing here touches the golfpfn
   code's own license.
2. Never commit TabPFN weights, fine-tuned or not, to the repository: that is Distribution under
   either license. Weights stay in the user's cache.
3. TabPFN-3.5 needs the user to log in to Prior Labs and accept terms we have not read, and binds
   its outputs to non-commercial use. TabPFN-v2 needs neither, at the cost of a weaker, older model.
4. Keep TabPFN as an optional dependency group, imported only by the comparison script
   (`tests/test_optional_deps.py` enforces it).
5. TabPFN-3.5's outputs may not be used to train a model competitive with it, and TabPFN-4's API
   terms name distillation as grounds for blocking an account: TabPFN stays a benchmark, never a source of training
   data or a component of a product built on this project.

Not read: the TabPFN-3 and 2.6 licenses, the v2 classifier license, the repository's NOTICE and
THIRD-PARTY-NOTICES files, and Prior Labs' privacy policy.
