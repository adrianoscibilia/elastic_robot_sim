"""Torch-free evaluation of ``dynamic_model_nn`` checkpoints on identification datasets.

Numpy-only (plus scipy and pandas) mirror of what ``dynamic_model_nn`` does at inference, so a checkpoint can be
scored anywhere the files are, without torch or pyarrow:

* :mod:`.minipq`: minimal Parquet reader (flat schemas; needs ``libsnappy.so.1`` and ``libzstd.so.1``).
* :mod:`.ptload`: ``.pt`` checkpoint reader without torch.
* :mod:`.npmodels`: the four tau-free model classes in float64 (``lnn_tau_res``, ``kalnn_tau_res``,
  ``lnn_twomass``, ``kalnn_twomass``); :class:`npmodels.FinalModel` loads a checkpoint.
* :mod:`.data`: ``CustomDataset``-equivalent loading of a Parquet file and its ``.contract.json``.
* :mod:`.evalcore`: rollout over whole bags with a burn-in mask.

Moved here from the private ``REFACTOR_SPECS/final_results/tools/real_eval`` folder, where the scripts that produced
the article's real zero-shot numbers still keep their own copies; the arithmetic is unchanged.  Consumers
(``plan4ari-dynid-bench`` ``tools/erd_sim_predictions.py``) put ``<repo>/src`` on ``sys.path`` and import
``elastic_sim.npeval``.
"""
