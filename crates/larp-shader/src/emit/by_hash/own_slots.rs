// The entries of `by_hash::OWN_SLOTS`: data only, read by the code there (which says what an
// entry means); not part of the translator's identity (`crate::sources`): each program's cache
// key takes what applies to it (`crate::emit::rules_for`).
&[
    // CS_RTConstantCostShadowsTileClassificationNormalCones (26206188): it sorts the tiles of
    // the local lights' shadow mask into the lists its trace programs run over. A wave's first
    // lane reserves for all (the first time at 0x2980-0x29d0: v_mbcnt, buffer_atomic_add,
    // v_readfirstlane) and each lane stores its record at the base plus its place. Host waves of 32 lanes do not come
    // together again after that block on every host: on NVIDIA lanes read a first lane that had
    // not reserved, about a third of the records went to places others wrote, and the list kept
    // last frame's records in the ones left over. Those tiles were not traced: squares of 8
    // pixels, black or lit, with rt_local_shadows above low. `wave_local` proves the rest of the
    // program and stops at its v_movrels_b32 (0x2524), which it takes to read every register.
    0x2620_6188_6907_2a85,
    // TV_GenerateTiles (1aa247ed; its reservations: `whole.rs`): the same loss with local
    // waves. Water tiles of 16 x 16 pixels without their transmitted light, dark or teal.
    0x1aa2_47ed_3653_b616,
]
