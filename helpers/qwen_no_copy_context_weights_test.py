import unittest
from qwen_no_copy_context_weights import lower


def original(offset=0,size=7680):
    return f'type Id=*mut c_void;let coeff1_bytes=(own_payload+{offset}) as *const u8;let coeff1=send_bytes(device,sel("newBufferWithBytes:length:options:"),coeff1_bytes as *const c_void,{size},0);'


class OwnRomViewsTests(unittest.TestCase):
    def test_page_padding_stays_in_own_unused_gap(self):
        result,meta=lower(original(),[{'payloadOffset':0,'bytes':7680},{'payloadOffset':16384,'bytes':16384}],32768)
        self.assertIn('coeff1_bytes as *const c_void,16384,0,std::ptr::null_mut()',result)
        self.assertIn('own_payload+0',result);self.assertEqual(meta['coefficientCpuToGpuCopies'],0)

    def test_incorrect_coefficient_extent_and_unaligned_address_rejected(self):
        for source,record in ((original(size=7679),{'payloadOffset':0,'bytes':7680}),(original(offset=4),{'payloadOffset':4,'bytes':7680})):
            with self.subTest(source=source),self.assertRaisesRegex(ValueError,'page-aligned'):lower(source,[record],32768)

    def test_padding_cannot_cross_payload_or_another_record(self):
        with self.assertRaises(ValueError):lower(original(),[{'payloadOffset':0,'bytes':7680}],7680)
        with self.assertRaisesRegex(ValueError,'another coefficient'):lower(original(),[{'payloadOffset':0,'bytes':7680},{'payloadOffset':8192,'bytes':32}],32768)


if __name__=='__main__':unittest.main()
