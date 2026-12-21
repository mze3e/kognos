export declare const VERSION: "0.0.1";

export interface KognosDescription {
  name: string;
  version: string;
  status: string;
  summary: string;
  homepage: string;
}

export declare function describe(): KognosDescription;
