// Preserve the capture rate in the source WAV; training resamples exactly once.
export function wav(chunks, rate) {
  const count = chunks.reduce((n, a) => n + a.length, 0);
  const bytes = new Uint8Array(44 + count * 2);
  const view = new DataView(bytes.buffer);
  function tag(i, s) { bytes.set(new TextEncoder().encode(s), i); }
  tag(0, "RIFF"); view.setUint32(4, bytes.length - 8, true); tag(8, "WAVE");
  tag(12, "fmt "); view.setUint32(16, 16, true); view.setUint16(20, 1, true);
  view.setUint16(22, 1, true); view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true); tag(36, "data");
  view.setUint32(40, count * 2, true);
  let offset = 44;
  for (const chunk of chunks) for (const value of chunk) {
    const x = Math.max(-1, Math.min(1, value));
    view.setInt16(offset, Math.round(x * (x < 0 ? 32768 : 32767)), true); offset += 2;
  }
  return bytes;
}

const crcTable = Uint32Array.from({length:256}, (_, n) => {
  for (let k = 0; k < 8; k++) n = (n & 1) ? 0xedb88320 ^ (n >>> 1) : n >>> 1;
  return n >>> 0;
});
function crc32(data) {
  let crc = 0xffffffff;
  for (const b of data) crc = crcTable[(crc ^ b) & 255] ^ (crc >>> 8);
  return (crc ^ 0xffffffff) >>> 0;
}

// ZIP STORE: source PCM is short. The archive opens in standard phone and desktop tools.
export function zip(files) {
  const local = [], directory = [];
  let offset = 0, directorySize = 0;
  function header(size) {
    const bytes = new Uint8Array(size), view = new DataView(bytes.buffer);
    return {bytes, short:(i,x)=>view.setUint16(i,x,true), long:(i,x)=>view.setUint32(i,x,true)};
  }
  for (const {name, bytes} of files) {
    const n = new TextEncoder().encode(name), crc = crc32(bytes);
    const l = header(30), d = header(46);
    l.long(0,0x04034b50); l.short(4,20); l.short(12,33); l.long(14,crc);
    l.long(18,bytes.length); l.long(22,bytes.length); l.short(26,n.length);
    d.long(0,0x02014b50); d.short(4,20); d.short(6,20); d.short(14,33); d.long(16,crc);
    d.long(20,bytes.length); d.long(24,bytes.length); d.short(28,n.length); d.long(42,offset);
    local.push(l.bytes,n,bytes); directory.push(d.bytes,n);
    offset += 30+n.length+bytes.length; directorySize += 46+n.length;
  }
  const end = header(22);
  end.long(0,0x06054b50); end.short(8,files.length); end.short(10,files.length);
  end.long(12,directorySize); end.long(16,offset);
  return new Blob([...local,...directory,end.bytes],{type:"application/zip"});
}
