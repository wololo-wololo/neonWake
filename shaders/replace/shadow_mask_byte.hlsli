// shadow_mask_byte.hlsli: the byte of the local lights' shadow mask that the lighting programs read, shared by
// the replacements that write it: CS_TraceShadowRays _Eighth (96ccb14ef981fd85), _Quarter (0e64f14fae060d04),
// _Half (002e93a6cc2aa355) and _FullAdaptive (dbdbf36298727135), and CS_DenoiseShadowMaskPoissonDisc
// (b1eb5db361c10621).
//
// The passes keep two atlases of 8 x 8 tiles, one byte a pixel, and the title's programs store the same byte in
// both: min(frames, 3) << 6 | round(63 sqrt(visibility)). The denoiser reads the first. The second is read by the
// next frame's traces as their history, which undo the packing, and by the lighting programs, which do not: they
// take the byte as visibility * 255. A pixel in full shadow with three frames behind it (0xC0) is lit by three
// quarters there, beside tiles the tile map holds as wholly in shadow (0): every shadow's edge is in steps of a
// tile.
//
// In the second atlas these programs store the visibility, without the root, in the upper six bits and the frames
// in the lower two: the lighting programs' reading is right to 3 / 255, and the history keeps both values. Every
// reader and writer of the second atlas here goes through these two functions; the first atlas keeps the title's
// byte. (The traces on the screen alone, eb9a057a81d18c42 and e6ac855a4cddb16d, are not replaced and store the
// title's byte in both.)

// The second atlas's byte of the title's byte b.
uint shadow_mask_lit(uint b)
{
    float root = float(b & 63u) / 63.0f;
    return (uint(mad(63.0f, root * root, 0.5f)) << 2u) | (b >> 6u);
}

// The title's low six bits, 63 sqrt(visibility), of a byte of the second atlas. The frames are its low two bits.
float shadow_history_root(uint b)
{
    return 63.0f * sqrt(float(b >> 2u) / 63.0f);
}
