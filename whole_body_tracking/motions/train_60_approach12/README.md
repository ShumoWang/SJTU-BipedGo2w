Training set: 60 carry clips (pedhoi_timescale2_54/passed, copied) + 12 approach-then-carry clips
(motions/approach/clips, from scripts/make_approach_refs.py --set train). Real files, no symlinks, so the
folder can be rsynced to a pod as is.

Validation (never trained on):
  motions/approach_unseen/clips   12 clips (make_approach_refs.py --set unseen)
    unseen_* (8)                  new approach geometry onto training carry clips
    unseen_heldout* (4)           approaches onto carry clips outside the training set
  motions/pedhoi_heldout          2 held-out carry clips, no approach
  motions/pedhoi_defective        14 removed carry clips
