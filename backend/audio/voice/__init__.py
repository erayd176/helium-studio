"""Everything the studio does with a voice besides recording it.

  analysis   what is in a recording: silence, speech or singing, which notes, which key
  take       one press of the talk button, placed on the loop it was performed over
  slicing    cutting the sung phrase out of a recording and laying it into a loop
  tuning     which notes are allowed over which chord, pitch correction, harmony voices
  dsp        moving pitch, timing and vocal-tract size of a voice (PSOLA + spectral shaping)
  kernels    the per-sample loops of the above, compiled, running without Python's lock
"""
