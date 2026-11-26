export class BpeByteMap {
  static readonly BYTE_TO_CHAR: readonly string[] = BpeByteMap.buildByteToChar();
  static readonly CHAR_TO_BYTE: ReadonlyMap<string, number> = BpeByteMap.buildCharToByte(
    BpeByteMap.BYTE_TO_CHAR,
  );

  static pieceToBytes(piece: string): Uint8Array {
    const out = new Uint8Array(piece.length);
    let len = 0;
    for (const char of piece) {
      const byte = BpeByteMap.CHAR_TO_BYTE.get(char);
      if (byte !== undefined) {
        out[len] = byte;
        len += 1;
      }
    }
    return out.subarray(0, len);
  }

  private static buildByteToChar(): string[] {
    const direct: number[] = [];
    for (let code = 33; code <= 126; code += 1) {
      direct.push(code);
    }
    for (let code = 161; code <= 172; code += 1) {
      direct.push(code);
    }
    for (let code = 174; code <= 255; code += 1) {
      direct.push(code);
    }
    const present = new Set(direct);
    const table = new Array<string>(256);
    for (const byte of direct) {
      table[byte] = String.fromCharCode(byte);
    }
    let extra = 0;
    for (let byte = 0; byte < 256; byte += 1) {
      if (!present.has(byte)) {
        table[byte] = String.fromCharCode(256 + extra);
        extra += 1;
      }
    }
    return table;
  }

  private static buildCharToByte(byteToChar: readonly string[]): Map<string, number> {
    const map = new Map<string, number>();
    for (let byte = 0; byte < byteToChar.length; byte += 1) {
      const char = byteToChar[byte];
      if (char !== undefined) {
        map.set(char, byte);
      }
    }
    return map;
  }
}
