// Ephemeral GPU memory and command ownership for one closed mathematical call.
#[derive(Clone,Copy)]
struct OwnedGpuView {buffer:Id,offset:usize,length:usize}
impl OwnedGpuView {
 #[inline(always)] fn len(&self)->usize {self.length}
 #[inline(always)] fn view(&self)->Self {*self}
 #[inline(always)] fn slice(&self,start:usize,end:usize)->Self {
  assert!(start<=end&&end<=self.length);
  Self{buffer:self.buffer,offset:self.offset+start*4,length:end-start}
 }
}
struct OwnedGpuBatch {device:Id,queue:Id,command:Id,pool:Id,buffers:std::cell::RefCell<Vec<Id>>,completed:std::cell::Cell<bool>}
extern "C" {
 #[link_name="objc_msgSend"] fn send_blit_copy(receiver:Id,selector:Id,source:Id,source_offset:usize,destination:Id,destination_offset:usize,size:usize);
}
impl OwnedGpuBatch {
 #[inline(always)] unsafe fn new()->Self {
  let pool=send0(class("NSAutoreleasePool"),sel("new"));
  let device=MTLCreateSystemDefaultDevice();assert!(!device.is_null());
  let queue=send0(device,sel("newCommandQueue"));assert!(!queue.is_null());
  let command=send0(queue,sel("commandBuffer"));assert!(!command.is_null());
  Self{device,queue,command,pool,buffers:std::cell::RefCell::new(Vec::new()),completed:std::cell::Cell::new(false)}
 }
 #[inline(always)] unsafe fn own(&self,buffer:Id,length:usize)->OwnedGpuView {
  assert!(!buffer.is_null());self.buffers.borrow_mut().push(buffer);
  OwnedGpuView{buffer,offset:0,length}
 }
 #[inline(always)] unsafe fn allocate(&self,length:usize)->OwnedGpuView {
  self.own(send_length(self.device,sel("newBufferWithLength:options:"),length*4,0),length)
 }
 #[inline(always)] unsafe fn upload(&self,input:&[f32])->OwnedGpuView {
  self.own(send_bytes(self.device,sel("newBufferWithBytes:length:options:"),input.as_ptr() as *const c_void,input.len()*4,0),input.len())
 }
 #[inline(always)] unsafe fn copy(&self,source:&OwnedGpuView,destination:&OwnedGpuView,destination_offset:usize) {
  assert!(destination_offset+source.length<=destination.length);
  let encoder=send0(self.command,sel("blitCommandEncoder"));assert!(!encoder.is_null());
  send_blit_copy(encoder,sel("copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:"),source.buffer,source.offset,destination.buffer,destination.offset+destination_offset*4,source.length*4);
  send0(encoder,sel("endEncoding"));
 }
 #[inline(always)] unsafe fn read(&self,output:&OwnedGpuView)->Vec<f32> {
  assert!(!self.completed.replace(true));
  send0(self.command,sel("commit"));send0(self.command,sel("waitUntilCompleted"));
  assert_eq!(send_status(self.command,sel("status")),4,"Owned GPU batch failed");
  std::slice::from_raw_parts((send0(output.buffer,sel("contents")) as *const u8).add(output.offset) as *const f32,output.length).to_vec()
 }
}
impl Drop for OwnedGpuBatch {
 #[inline(always)] fn drop(&mut self) {unsafe{
  if !self.completed.get(){send0(self.command,sel("commit"));send0(self.command,sel("waitUntilCompleted"));}
  for buffer in self.buffers.get_mut().drain(..){send0(buffer,sel("release"));}
  send0(self.queue,sel("release"));send0(self.device,sel("release"));send0(self.pool,sel("drain"));
 }}
}
struct OwnedGpuPacked<'a> {batch:&'a OwnedGpuBatch,storage:OwnedGpuView,length:usize}
impl<'a> OwnedGpuPacked<'a> {
 #[inline(always)] fn from_view(batch:&'a OwnedGpuBatch,storage:OwnedGpuView)->Self {Self{batch,storage,length:storage.length}}
 #[inline(always)] unsafe fn with_capacity(batch:&'a OwnedGpuBatch,capacity:usize)->Self {
  Self{batch,storage:batch.allocate(capacity),length:0}
 }
 #[inline(always)] fn len(&self)->usize {self.length}
 #[inline(always)] fn view(&self)->OwnedGpuView {self.storage.slice(0,self.length)}
 #[inline(always)] fn slice(&self,start:usize,end:usize)->OwnedGpuView {assert!(end<=self.length);self.storage.slice(start,end)}
 #[inline(always)] unsafe fn extend_from_slice(&mut self,input:&OwnedGpuView) {
  let required=self.length+input.length;
  if required>self.storage.length {
   let next=self.batch.allocate(required);
   self.batch.copy(&self.view(),&next,0);self.storage=next;
  }
  self.batch.copy(input,&self.storage,self.length);self.length=required;
 }
}
