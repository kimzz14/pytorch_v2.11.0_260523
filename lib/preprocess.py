import pandas as pd
import numpy as np
from torch.utils.data import Dataset
import torch

class KWheatDataSet1(Dataset):
    def __init__(self, vcfFile, phenoFile, phenoName):
        sampleID_LIST, self.phenotype_series = self.read_pheno(phenoFile, phenoName)
        self.geno_df, sampleID_LIST = self.read_VCF(vcfFile, sampleID_LIST)
        self.phenotype_series = self.phenotype_series.loc[sampleID_LIST]

    def __len__(self):
        return len(self.phenotype_series)
    
    def __getitem__(self, idx):
        genotype  = torch.tensor(self.geno_df.iloc[idx].values, dtype=torch.float)#.unsqueeze(0)
        phenotype = torch.tensor(self.phenotype_series.iloc[idx], dtype=torch.float).unsqueeze(0)
        return genotype, phenotype
    
    def read_pheno(self, fileName, phenoName):
        fin = open(fileName)
        # Read the first line (header)
        legend_LIST = fin.readline().rstrip('\n').split('\t')

        phenoIDX = legend_LIST.index(phenoName)

        sampleID_LIST = []
        phenoValue_LIST = []

        # Read each line and extract phenotype values (excluding 'NA')
        for line in fin:
            data_LIST = line.rstrip('\n').split('\t')
            phenoValue = data_LIST[phenoIDX]

            if phenoValue == 'NA': continue
            sampleID = data_LIST[0]
            sampleID_LIST += [sampleID]

            phenoValue = float(phenoValue)
            phenoValue_LIST += [phenoValue]
        fin.close()

        # Convert phenotype_values to pandas Series
        phenotype_series = pd.Series(phenoValue_LIST, index=sampleID_LIST)

        return sampleID_LIST, phenotype_series

    
    def read_VCF(self, fileName, sampleID_LIST):
        fin = open(fileName)
        legend_LIST = fin.readline().rstrip('\n').split('\t')

        sampleIDX_LIST = []
        _sampleID_LIST = []
        for sampleID in sampleID_LIST:
            if legend_LIST.count(sampleID) == 0: continue
            sampleIDX = legend_LIST.index(sampleID)
            sampleIDX_LIST += [sampleIDX]
            _sampleID_LIST += [sampleID]

        sampleID_LIST = _sampleID_LIST

        variantN = 0
        for line in fin:
            variantN += 1
        fin.close()

        print(f'sampleN: {len(sampleID_LIST)}, variantN: {variantN}')

        geno_array = np.zeros((len(sampleID_LIST), variantN * 4), dtype=int)

        fin = open(fileName)
        _tmp = fin.readline().rstrip('\n').split('\t')

        for variantIDX, line in enumerate(fin):
            if variantIDX%10000 == 9999:
                print(variantIDX + 1)
            data_LIST = line.rstrip('\n').split('\t')

            genotype_LIST = [data_LIST[sampleIDX] for sampleIDX in sampleIDX_LIST]

            for sampleIDX, genotype in enumerate(genotype_LIST):
                if genotype == '0/0':
                    geno_array[sampleIDX, variantIDX*4 + 0] = 1
                elif genotype == '0/1':
                    geno_array[sampleIDX, variantIDX*4 + 1] = 1
                elif genotype == '1/1':
                    geno_array[sampleIDX, variantIDX*4 + 2] = 1
                elif genotype == './.':
                    geno_array[sampleIDX, variantIDX*4 + 3] = 1
                else:
                    print('Unexpected genotype:', genotype)
        fin.close()

        geno_df = pd.DataFrame(geno_array, index=sampleID_LIST)
        return geno_df, sampleID_LIST

class KWheatDataSet2(Dataset):
    def __init__(self, fileName):
        self.geno_df, self.sampleID_LIST = self.read_VCF(fileName)
    
    def __len__(self):
        return len(self.sampleID_LIST)
    
    def __getitem__(self, idx):
        return torch.tensor(self.geno_df.iloc[idx].values, dtype=torch.float)
    
    def read_VCF(self, fileName):
        fin = open(fileName)
        legend_LIST = fin.readline().rstrip('\n').split('\t')

        sampleID_sIDX = legend_LIST.index('FORMAT') + 1

        sampleID_LIST = legend_LIST[legend_LIST.index('FORMAT') + 1:]
        sampleIDX_LIST = list(range(legend_LIST.index('FORMAT') + 1, len(legend_LIST)))

        variantN = 0
        for line in fin:
            variantN += 1
        fin.close()

        print(f'sampleN: {len(sampleID_LIST)}, variantN: {variantN}')

        geno_array = np.zeros((len(sampleID_LIST), variantN * 4), dtype=int)

        fin = open(fileName)
        _tmp = fin.readline().rstrip('\n').split('\t')

        for variantIDX, line in enumerate(fin):
            if variantIDX%10000 == 9999:
                print(variantIDX + 1)
            data_LIST = line.rstrip('\n').split('\t')

            for sampleIDX, genotype in enumerate(data_LIST[sampleID_sIDX:]):
                if genotype == '0/0':
                    geno_array[sampleIDX, variantIDX*4 + 0] = 1
                elif genotype == '0/1':
                    geno_array[sampleIDX, variantIDX*4 + 1] = 1
                elif genotype == '1/1':
                    geno_array[sampleIDX, variantIDX*4 + 2] = 1
                elif genotype == './.':
                    geno_array[sampleIDX, variantIDX*4 + 3] = 1
                else:
                    print('Unexpected genotype:', genotype)
        fin.close()

        geno_df = pd.DataFrame(geno_array, index=sampleID_LIST)
        return geno_df, sampleID_LIST

if __name__ == "__main__":
    genotype = Genotype('input.vcf')
    print(genotype[0])