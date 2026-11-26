import { BackendDescriptor } from './backend.dto';

export abstract class BackendContract {
  abstract readonly descriptor: BackendDescriptor;
}
