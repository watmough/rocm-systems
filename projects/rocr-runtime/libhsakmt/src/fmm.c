/*
 * Copyright © 2014 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person
 * obtaining a copy of this software and associated documentation
 * files (the "Software"), to deal in the Software without
 * restriction, including without limitation the rights to use, copy,
 * modify, merge, publish, distribute, sublicense, and/or sell copies
 * of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including
 * the next paragraph) shall be included in all copies or substantial
 * portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
 * NONINFRINGEMENT.  IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
 * HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
 * WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */

#define _GNU_SOURCE
#include "libhsakmt.h"
#include "fmm.h"
#include "hsakmt/hsakmtmodel.h"
#include "hsakmt/linux/kfd_ioctl.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <inttypes.h>
#include <sys/mman.h>
#include <sys/time.h>
#include <errno.h>
#include <assert.h>

#include <numa.h>
#include <numaif.h>
#include "rbtree.h"
#include <amdgpu.h>

#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include "hsakmt/linux/udmabuf.h"

#ifndef MPOL_F_STATIC_NODES
/* Bug in numaif.h, this should be defined in there. Definition copied
 * from linux/mempolicy.h.
 */
#define MPOL_F_STATIC_NODES     (1 << 15)
#endif

#define NON_VALID_GPU_ID 0

#define INIT_MANAGEABLE_APERTURE(base_value, limit_value) {	\
	.base = (void *) base_value,				\
	.limit = (void *) limit_value,				\
	.align = 0,						\
	.guard_pages = 1,					\
	.vm_ranges = NULL,					\
	.fmm_mutex = PTHREAD_MUTEX_INITIALIZER,			\
	.is_cpu_accessible = false,				\
	.ops = &reserved_aperture_ops				\
	}

#define container_of(ptr, type, member) ({			\
		char *__mptr = (void *)(ptr);			\
		((type *)(__mptr - offsetof(type, member))); })

#define rb_entry(ptr, type, member)				\
		container_of(ptr, type, member)

#define vm_object_entry(n, is_userptr) ({			\
		(is_userptr) == 0 ?				\
		rb_entry(n, vm_object_t, node) :		\
		rb_entry(n, vm_object_t, user_node); })

#define vm_object_tree(app, is_userptr)				\
		((is_userptr) ? &(app)->user_tree : &(app)->tree)

/*
 * support up to 57bit VA and 48bit VA
 */
#define START_NON_CANONICAL_ADDR (1ULL << 56)
#define END_NON_CANONICAL_ADDR (~0ULL - (1ULL << 56))

struct vm_object {
	void *start;
	void *userptr;
	uint64_t userptr_size;
	uint64_t size; /* size allocated on GPU. When the user requests a random
			* size, Thunk aligns it to page size and allocates this
			* aligned size on GPU
			*/
	uint32_t node_id;
	rbtree_node_t node;
	rbtree_node_t user_node;

	HsaMemFlags mflags; /* memory allocation flags */
	/* Registered nodes to map on SVM mGPU */
	uint32_t *registered_device_id_array;
	uint32_t registered_device_id_array_size;
	uint32_t *registered_node_id_array;
	uint32_t registration_count; /* the same memory region can be registered multiple times */
	/* Nodes that mapped already */
	uint32_t *mapped_device_id_array;
	uint32_t mapped_device_id_array_size;
	uint32_t *mapped_node_id_array;
	uint32_t mapping_count;
	/* Metadata of imported graphics buffers */
	void *metadata;
	/* User data associated with the memory */
	void *user_data;
	/* Flag to indicate imported KFD buffer */
	bool is_imported_kfd_bo;
#ifdef SANITIZER_AMDGPU
	int mmap_flags;
	int mmap_fd;
	off_t mmap_offset;
#endif
	uint32_t handle_num; /* number of handles */
	uint64_t handles[]; /* kfd handles array */
};
typedef struct vm_object vm_object_t;

struct vm_area {
	void *start;
	void *end;
	struct vm_area *next;
	struct vm_area *prev;
};
typedef struct vm_area vm_area_t;

/* Memory manager for an aperture */
typedef struct manageable_aperture manageable_aperture_t;

/* Aperture management function pointers to allow different management
 * schemes.
 */
typedef struct {
	void *(*allocate_area_aligned)(manageable_aperture_t *aper, void *addr,
				       uint64_t size, uint64_t align);
	void (*release_area)(manageable_aperture_t *aper,
			     void *addr, uint64_t size);
} manageable_aperture_ops_t;

/* Reserved aperture type managed by its own address allocator */
static void *reserved_aperture_allocate_aligned(manageable_aperture_t *aper,
						void *addr,
						uint64_t size, uint64_t align);
static void reserved_aperture_release(manageable_aperture_t *aper,
				      void *addr, uint64_t size);

static int bind_mem_to_numa(uint32_t node_id, void *mem,
			    uint64_t SizeInBytes, HsaMemFlags mflags);

static const manageable_aperture_ops_t reserved_aperture_ops = {
	reserved_aperture_allocate_aligned,
	reserved_aperture_release
};

/* Unreserved aperture type using mmap to allocate virtual address space */
static void *mmap_aperture_allocate_aligned(manageable_aperture_t *aper,
					    void *addr,
					    uint64_t size, uint64_t align);
static void mmap_aperture_release(manageable_aperture_t *aper,
				  void *addr, uint64_t size);
static const manageable_aperture_ops_t mmap_aperture_ops = {
	mmap_aperture_allocate_aligned,
	mmap_aperture_release
};

struct manageable_aperture {
	void *base;
	void *limit;
	uint64_t align;
	uint32_t alignment_order; /* Alignment for mmap aperture allocations:
			* alignment_size = PAGE_SIZE << alignment_order
			* Not used by non-mmap apertures (left as 0,
			* which would correspond to PAGE_SIZE alignment).
			*/
	uint32_t guard_pages;
	vm_area_t *vm_ranges;
	rbtree_t tree;
	rbtree_t user_tree;
	pthread_mutex_t fmm_mutex;
	bool is_cpu_accessible;
	const manageable_aperture_ops_t *ops;
};

typedef struct {
	void *base;
	void *limit;
} aperture_t;

typedef struct {
	uint32_t gpu_id;
	uint32_t device_id;
	uint32_t node_id;
	uint64_t local_mem_size;
	HSA_ENGINE_ID EngineId;
	aperture_t lds_aperture;
	aperture_t scratch_aperture;
	aperture_t mmio_aperture;
	manageable_aperture_t scratch_physical; /* For dGPU, scratch physical is allocated from
						 * dgpu_aperture. When requested by RT, each
						 * GPU will get a differnt range
						 */
	manageable_aperture_t gpuvm_aperture;   /* used for GPUVM on APU, outsidethe canonical address range */
	int drm_render_fd;
	uint32_t usable_peer_id_num;
	uint32_t *usable_peer_id_array;
	int drm_render_minor;
} gpu_mem_t;

enum svm_aperture_type {
	SVM_DEFAULT = 0,
	SVM_COHERENT,
	SVM_APERTURE_NUM
};

/* The main structure for dGPU Shared Virtual Memory Management */
typedef struct {
	/* Two apertures can have different MTypes (for coherency) */
	manageable_aperture_t apertures[SVM_APERTURE_NUM];

	/* Pointers to apertures, may point to the same aperture on
	 * GFXv9 and later, where MType is not based on apertures
	 */
	manageable_aperture_t *dgpu_aperture;
	manageable_aperture_t *dgpu_alt_aperture;

	/* whether to use userptr for paged memory */
	bool userptr_for_paged_mem;

	/* whether to check userptrs on registration */
	bool check_userptr;

	/* whether to check reserve svm on registration */
	bool reserve_svm;

	/* whether all memory is coherent (GPU cache disabled) */
	bool disable_cache;
} svm_t;

struct hsa_kfd_fmm_context
{
	/* The other apertures are specific to each GPU. gpu_mem_t manages GPU
	 * specific memory apertures.
	 */
	gpu_mem_t *gpu_mem;
	unsigned int gpu_mem_count;
	gpu_mem_t *first_gpu_mem;

	/* GPU node array for default mappings */
	uint32_t all_gpu_id_array_size;
	uint32_t *all_gpu_id_array;

	void *dgpu_shared_aperture_base;
	void *dgpu_shared_aperture_limit;

	svm_t svm;

	/* On APU, for memory allocated on the system memory that GPU doesn't
	 * access via GPU driver, they are not managed by GPUVM. cpuvm_aperture
	 * keeps track of this part of memory.
	 * Each context has its own tracking.
	 */
	manageable_aperture_t cpuvm_aperture;

	/* mem_handle_aperture is used to generate memory handles for allocations
	 * that don't have a valid virtual address. its size is 47bits.
	 * Each context has its own handle space.
	 */
	manageable_aperture_t mem_handle_aperture;

#define DRM_FIRST_RENDER_NODE 128
#define DRM_LAST_RENDER_NODE 255

	/* The VMs from DRM render nodes are used by KFD for the lifetime of
	 * the process. Therefore we have to keep using the same FDs for the
	 * lifetime of the process, even when we close and reopen KFD. There
	 * are up to 128 render nodes that we cache in this array.
	 */
	int drm_render_fds[DRM_LAST_RENDER_NODE + 1 - DRM_FIRST_RENDER_NODE];

	/* amdgpu device handle for each gpu that libdrm uses */
	struct amdgpu_device *amdgpu_handle[DRM_LAST_RENDER_NODE + 1 - DRM_FIRST_RENDER_NODE];
};

struct hsa_kfd_fmm_context *hsakmt_kfdcontext_get_fmm_context(HsaKFDContext *ctx)
{
	assert(ctx);
	if (!ctx) {
		pr_err("Expected a non-null ptr for HsaKFDContext");
		return NULL;
	}

	if (ctx->fmm_context)
		return ctx->fmm_context;

	ctx->fmm_context = calloc(1, sizeof(struct hsa_kfd_fmm_context));
	if (!ctx->fmm_context) {
		pr_err("Alloc memory failed for struct hsa_kfd_fmm_context size %zu\n",
				 sizeof(struct hsa_kfd_fmm_context));
		return NULL;
	}

	/* Initialize svm members */
	manageable_aperture_t init_aperture = INIT_MANAGEABLE_APERTURE(0, 0);
	manageable_aperture_t mem_handle_init = INIT_MANAGEABLE_APERTURE(START_NON_CANONICAL_ADDR, (START_NON_CANONICAL_ADDR + (1ULL << 47)));

	ctx->fmm_context->svm.apertures[SVM_DEFAULT] = init_aperture;
	ctx->fmm_context->svm.apertures[SVM_COHERENT] = init_aperture;
	ctx->fmm_context->svm.dgpu_aperture = NULL;
	ctx->fmm_context->svm.dgpu_alt_aperture = NULL;
	ctx->fmm_context->svm.userptr_for_paged_mem = false;
	ctx->fmm_context->svm.check_userptr = false;
	ctx->fmm_context->svm.reserve_svm = false;
	ctx->fmm_context->svm.disable_cache = false;

	/* Initialize cpuvm_aperture */
	ctx->fmm_context->cpuvm_aperture = init_aperture;

	/* Initialize mem_handle_aperture */
	ctx->fmm_context->mem_handle_aperture = mem_handle_init;

	return ctx->fmm_context;
}

/* IPC structures and helper functions */
typedef enum _HSA_APERTURE {
	HSA_APERTURE_UNSUPPORTED = 0,
	HSA_APERTURE_DGPU,
	HSA_APERTURE_DGPU_ALT,
	HSA_APERTURE_GPUVM,
	HSA_APERTURE_CPUVM,
	HSA_APERTURE_MEMHANDLE
} HSA_APERTURE;

typedef struct _HsaApertureInfo {
	HSA_APERTURE	type;		// Aperture type
	HSAuint32	idx;		// Aperture index
} HsaApertureInfo;

typedef struct _HsaSharedMemoryStruct {
	HSAuint32	ShareHandle[4];
	HsaApertureInfo	ApeInfo;
	HSAuint32	SizeInPages;
	HSAuint32	ExportGpuId;
} HsaSharedMemoryStruct;

static inline const HsaSharedMemoryStruct *to_const_hsa_shared_memory_struct(
			const HsaSharedMemoryHandle *SharedMemoryHandle)
{
	return (const HsaSharedMemoryStruct *)SharedMemoryHandle;
}

static inline HsaSharedMemoryStruct *to_hsa_shared_memory_struct(
			HsaSharedMemoryHandle *SharedMemoryHandle)
{
	return (HsaSharedMemoryStruct *)SharedMemoryHandle;
}

__attribute__((unused))
static inline HsaSharedMemoryHandle *to_hsa_shared_memory_handle(
			HsaSharedMemoryStruct *SharedMemoryStruct)
{
	return (HsaSharedMemoryHandle *)SharedMemoryStruct;
}

static int __fmm_release(HsaKFDContext *ctx, vm_object_t *object, manageable_aperture_t *aperture);
static int _fmm_unmap_from_gpu_scratch(HsaKFDContext *ctx, uint32_t gpu_id,
				       manageable_aperture_t *aperture, void *address);
static void print_device_id_array(uint32_t *device_id_array, uint32_t device_id_array_size);

static vm_area_t *vm_create_and_init_area(void *start, void *end)
{
	vm_area_t *area = (vm_area_t *) malloc(sizeof(vm_area_t));

	if (area) {
		area->start = start;
		area->end = end;
		area->next = area->prev = NULL;
	}

	return area;
}

/* One huge page smaller than 512GB system buffer limit,
 * because 512GB allocation will cause TTM failure.
 */
#define BIGGEST_SINGLE_BUF_SIZE ((1ULL << 39) - GPU_HUGE_PAGE_SIZE)

static vm_object_t *vm_create_and_init_object(void *start, uint64_t size,
					      uint64_t handle, HsaMemFlags mflags)
{
	vm_object_t *object;
	uint64_t handle_array_size = (size + BIGGEST_SINGLE_BUF_SIZE - 1) /
				     BIGGEST_SINGLE_BUF_SIZE;

	object = (vm_object_t *) malloc(sizeof(vm_object_t) +
		 handle_array_size * sizeof(uint64_t));

	if (object) {
		object->start = start;
		object->userptr = NULL;
		object->userptr_size = 0;
		object->size = size;
		object->handles[0] = handle;
		object->handle_num = 1;
		object->registered_device_id_array_size = 0;
		object->mapped_device_id_array_size = 0;
		object->registered_device_id_array = NULL;
		object->mapped_device_id_array = NULL;
		object->registered_node_id_array = NULL;
		object->mapped_node_id_array = NULL;
		object->registration_count = 0;
		object->mapping_count = 0;
		object->mflags = mflags;
		object->metadata = NULL;
		object->user_data = NULL;
		object->is_imported_kfd_bo = false;
		object->node.key = rbtree_key((unsigned long)start, size);
		object->user_node.key = rbtree_key(0, 0);
#ifdef SANITIZER_AMDGPU
		object->mmap_fd = 0;
#endif
	}

	return object;
}


static void vm_remove_area(manageable_aperture_t *app, vm_area_t *area)
{
	vm_area_t *next;
	vm_area_t *prev;

	next = area->next;
	prev = area->prev;

	if (!prev) /* The first element */
		app->vm_ranges = next;
	else
		prev->next = next;

	if (next) /* If not the last element */
		next->prev = prev;

	free(area);
}

static void vm_remove_object(manageable_aperture_t *app, vm_object_t *object)
{
	/* Free allocations inside the object */
	if (object->registered_device_id_array)
		free(object->registered_device_id_array);

	if (object->mapped_device_id_array)
		free(object->mapped_device_id_array);

	if (object->metadata)
		free(object->metadata);

	if (object->registered_node_id_array)
		free(object->registered_node_id_array);
	if (object->mapped_node_id_array)
		free(object->mapped_node_id_array);

	hsakmt_rbtree_delete(&app->tree, &object->node);
	if (object->userptr)
		hsakmt_rbtree_delete(&app->user_tree, &object->user_node);

	free(object);
}

static void vm_add_area_after(vm_area_t *after_this, vm_area_t *new_area)
{
	vm_area_t *next = after_this->next;

	after_this->next = new_area;
	new_area->next = next;

	new_area->prev = after_this;
	if (next)
		next->prev = new_area;
}

static void vm_split_area(manageable_aperture_t *app, vm_area_t *area,
				void *address, uint64_t MemorySizeInBytes)
{
	/*
	 * The existing area is split to: [area->start, address - 1]
	 * and [address + MemorySizeInBytes, area->end]
	 */
	vm_area_t *new_area = vm_create_and_init_area(
				VOID_PTR_ADD(address, MemorySizeInBytes),
				area->end);

	if (new_area == NULL) {
		pr_err("[%s] Failed to create new area during split.", __func__);
		return;
	}
	/* Shrink the existing area */
	area->end = VOID_PTR_SUB(address, 1);

	vm_add_area_after(area, new_area);
}

static vm_object_t *vm_find_object_by_address_userptr(manageable_aperture_t *app,
					const void *address, uint64_t size, int is_userptr)
{
	vm_object_t *cur = NULL;

	rbtree_t *tree = vm_object_tree(app, is_userptr);
	rbtree_key_t key = rbtree_key((unsigned long)address, size);
	void *start;
	uint64_t s;

	/* rbtree_lookup_nearest(,,,RIGHT) will return a node with
	 * its size >= key.size and its address >= key.address
	 * if there are two nodes with format(address, size),
	 * (0x100, 16) and (0x110, 8). the key is (0x100, 0),
	 * then node (0x100, 16) will be returned.
	 */
	rbtree_node_t *n = rbtree_lookup_nearest(tree, &key, LKP_ALL, RIGHT);

	if (n) {
		cur = vm_object_entry(n, is_userptr);
		if (is_userptr == 0) {
			start = cur->start;
			s = cur->size;
		} else {
			start = cur->userptr;
			s = cur->userptr_size;
		}

		if (start != address)
			return NULL;

		if (size)
			return size == s ? cur : NULL;

		/* size is 0, make sure there is only one node whose address == key.address*/
		key = rbtree_key((unsigned long)address, (unsigned long)-1);
		rbtree_node_t *rn = rbtree_lookup_nearest(tree, &key, LKP_ALL, LEFT);

		if (rn != n)
			return NULL;
	}

	return cur; /* NULL if not found */
}


static vm_object_t *vm_find_object_by_address_userptr_range(manageable_aperture_t *app,
						    const void *address, int is_userptr)
{
	vm_object_t *cur = NULL;
	rbtree_t *tree = vm_object_tree(app, is_userptr);
	rbtree_key_t key = rbtree_key((unsigned long)address, 0);
	rbtree_node_t *rn = rbtree_lookup_nearest(tree, &key, LKP_ALL, RIGHT);
	rbtree_node_t *ln;
	void *start;
	uint64_t size;

	/* all nodes might sit on left side of *address*, in this case rn is NULL.
	 * So pick up the rightest one as rn.
	 */
	if (!rn)
		rn = rbtree_min_max(tree, RIGHT);

	if (is_userptr) {
		/* userptr might overlap. Need walk through the tree from right to left as only left nodes
		 * can obtain the *address*
		 */
		ln = rbtree_min_max(tree, LEFT);
	} else {
		/* if key->size is -1, it match the node with start <= address.
		 * if key->size is 0, it match the node with start < address.
		 */
		key = rbtree_key((unsigned long)address, -1);
		ln = rbtree_lookup_nearest(tree, &key, LKP_ALL, LEFT);
	}
	if (!ln)
		return NULL;

	while (rn) {
		cur = vm_object_entry(rn, is_userptr);
		if (is_userptr == 0) {
			start = cur->start;
			size = cur->size;
		} else {
			start = cur->userptr;
			size = cur->userptr_size;
		}

		if (address >= start &&
				(uint64_t)address < ((uint64_t)start + size))
			break;

		cur = NULL;

		if (ln == rn)
			break;

		rn = hsakmt_rbtree_prev(tree, rn);
	}

	return cur; /* NULL if not found */
}

static vm_object_t *vm_find_object_by_address(manageable_aperture_t *app,
					const void *address, uint64_t size)
{
	return vm_find_object_by_address_userptr(app, address, size, 0);
}

static vm_object_t *vm_find_object_by_address_range(manageable_aperture_t *app,
						    const void *address)
{
	return vm_find_object_by_address_userptr_range(app, address, 0);
}

static vm_object_t *vm_find_object_by_userptr(manageable_aperture_t *app,
					const void *address, HSAuint64 size)
{
	return vm_find_object_by_address_userptr(app, address, size, 1);
}

static vm_object_t *vm_find_object_by_userptr_range(manageable_aperture_t *app,
						const void *address)
{
	return vm_find_object_by_address_userptr_range(app, address, 1);
}

static vm_area_t *vm_find(manageable_aperture_t *app, void *address)
{
	vm_area_t *cur = app->vm_ranges;

	/* Look up the appropriate address range containing the given address */
	while (cur) {
		if (cur->start <= address && cur->end >= address)
			break;
		cur = cur->next;
	};

	return cur; /* NULL if not found */
}

static bool aperture_is_valid(void *app_base, void *app_limit)
{
	if (app_base && app_limit && app_base < app_limit)
		return true;
	return false;
}

/* Align size of a VM area
 *
 * Leave at least one guard page after every object to catch
 * out-of-bounds accesses with VM faults.
 */
static uint64_t vm_align_area_size(manageable_aperture_t *app, uint64_t size)
{
	return size + (uint64_t)app->guard_pages * PAGE_SIZE;
}

/*
 * Assumes that fmm_mutex is locked on entry.
 */
static void reserved_aperture_release(manageable_aperture_t *app,
				      void *address,
				      uint64_t MemorySizeInBytes)
{
	vm_area_t *area;
	uint64_t SizeOfRegion;

	MemorySizeInBytes = vm_align_area_size(app, MemorySizeInBytes);

	area = vm_find(app, address);
	if (!area)
		return;

	SizeOfRegion = VOID_PTRS_SUB(area->end, area->start) + 1;

	/* check if block is whole region or part of it */
	if (SizeOfRegion == MemorySizeInBytes) {
		vm_remove_area(app, area);
	} else if (SizeOfRegion > MemorySizeInBytes) {
		/* shrink from the start */
		if (area->start == address)
			area->start =
				VOID_PTR_ADD(area->start, MemorySizeInBytes);
		/* shrink from the end */
		else if (VOID_PTRS_SUB(area->end, address) + 1 ==
				MemorySizeInBytes)
			area->end = VOID_PTR_SUB(area->end, MemorySizeInBytes);
		/* split the area */
		else
			vm_split_area(app, area, address, MemorySizeInBytes);
	}

	if (app->is_cpu_accessible) {
		void *mmap_ret;

		/* Reset NUMA policy */
		mbind(address, MemorySizeInBytes, MPOL_DEFAULT, NULL, 0, 0);

		/* Remove any CPU mapping, but keep the address range reserved */
		mmap_ret = mmap(address, MemorySizeInBytes, PROT_NONE,
			MAP_ANONYMOUS | MAP_NORESERVE | MAP_PRIVATE | MAP_FIXED,
			-1, 0);
		if (mmap_ret == MAP_FAILED && errno == ENOMEM) {
			/* When mmap count reaches max_map_count, any mmap will
			 * fail. Reduce the count with munmap then map it as
			 * NORESERVE immediately.
			 */
			if (munmap(address, MemorySizeInBytes) == 0) {
				/* After unmapping, try mmap again and handle failure
				 * */
				mmap_ret = mmap(address, MemorySizeInBytes, PROT_NONE,
						MAP_ANONYMOUS | MAP_NORESERVE | MAP_PRIVATE | MAP_FIXED,
						-1, 0);
				if (mmap_ret == MAP_FAILED) {
					/* Handle mmap failure gracefully, log if needed */
					pr_err("Failed to remap memory after unmap\n");
				}
			} else {
				/* Handle munmap failure if needed */
				pr_err("Failed to unmap memory\n");
			}
		}
	}
}

/*
 * returns allocated address or NULL. Assumes, that fmm_mutex is locked
 * on entry.
 */
static void *reserved_aperture_allocate_aligned(manageable_aperture_t *app,
						void *address,
						uint64_t MemorySizeInBytes,
						uint64_t align)
{
	uint64_t offset = 0, orig_align = align;
	vm_area_t *cur, *next;
	void *start;

	if (align < app->align)
		align = app->align;

	/* Align big buffers to the next power-of-2 up to huge page
	 * size for flexible fragment size TLB optimizations
	 */
	while (align < GPU_HUGE_PAGE_SIZE && MemorySizeInBytes >= (align << 1))
		align <<= 1;

	/* If no specific alignment was requested, align the end of
	 * buffers instead of the start. For fragment optimizations,
	 * aligning the start or the end achieves the same effective
	 * optimization. End alignment to the TLB cache line size is
	 * needed as a workaround for TLB issues on some older GPUs.
	 */
	if (orig_align <= (uint64_t)PAGE_SIZE)
		offset = align - (MemorySizeInBytes & (align - 1));

	MemorySizeInBytes = vm_align_area_size(app, MemorySizeInBytes);

	/* Find a big enough "hole" in the address space */
	cur = NULL;
	next = app->vm_ranges;
	start = address ? address :
		(void *)(ALIGN_UP((uint64_t)app->base, align) + offset);
	while (next) {
		if (next->start > start &&
		    VOID_PTRS_SUB(next->start, start) >= MemorySizeInBytes)
			break;

		cur = next;
		next = next->next;
		if (!address)
			start = (void *)(ALIGN_UP((uint64_t)cur->end + 1, align) + offset);
	}
	if (!next && VOID_PTRS_SUB(app->limit, start) + 1 < MemorySizeInBytes)
		/* No hole found and not enough space after the last area */
		return NULL;

	if (cur && address && address < (void *)ALIGN_UP((uint64_t)cur->end + 1, align))
		/* Required address is not free or overlaps */
		return NULL;

	if (cur && VOID_PTR_ADD(cur->end, 1) == start) {
		/* extend existing area */
		cur->end = VOID_PTR_ADD(start, MemorySizeInBytes-1);
	} else {
		vm_area_t *new_area;
		/* create a new area between cur and next */
		new_area = vm_create_and_init_area(start,
				VOID_PTR_ADD(start, (MemorySizeInBytes - 1)));
		if (!new_area)
			return NULL;
		new_area->next = next;
		new_area->prev = cur;
		if (cur)
			cur->next = new_area;
		else
			app->vm_ranges = new_area;
		if (next)
			next->prev = new_area;
	}

	return start;
}

void *hsakmt_mmap_allocate_aligned(int prot, int flags, uint64_t size, uint64_t align,
			    uint64_t guard_size, void *aper_base, void *aper_limit, int fd)
{
	void *addr, *aligned_addr, *aligned_end, *mapping_end;
	uint64_t aligned_padded_size;

	aligned_padded_size = size + guard_size * 2 + (align - PAGE_SIZE);

	/* Map memory PROT_NONE to alloc address space only */
	addr = mmap(0, aligned_padded_size, PROT_NONE, flags | MAP_ANONYMOUS, -1, 0);
	if (addr == MAP_FAILED) {
		pr_err("mmap failed: %s\n", strerror(errno));
		return NULL;
	}

	/* Adjust for alignment and guard pages */
	aligned_addr = (void *)ALIGN_UP((uint64_t)addr + guard_size, align);
	if (aligned_addr < aper_base ||
	    VOID_PTR_ADD(aligned_addr, size - 1) > aper_limit) {
		pr_err("mmap returned %p, out of range %p-%p\n", aligned_addr,
		       aper_base, aper_limit);
		munmap(addr, aligned_padded_size);
		return NULL;
	}

	/* Unmap padding and guard pages */
	if (aligned_addr > addr)
		munmap(addr, VOID_PTRS_SUB(aligned_addr, addr));

	aligned_end = VOID_PTR_ADD(aligned_addr, size);
	mapping_end = VOID_PTR_ADD(addr, aligned_padded_size);
	if (mapping_end > aligned_end)
		munmap(aligned_end, VOID_PTRS_SUB(mapping_end, aligned_end));

	if (prot == PROT_NONE)
		return aligned_addr;

	/*  MAP_FIXED to the aligned address with required prot */
	addr = mmap(aligned_addr, size, prot, flags | MAP_FIXED, fd, 0);
	if (addr == MAP_FAILED) {
		pr_err("mmap failed: %s\n", strerror(errno));
		return NULL;
	}

	return addr;
}

static void *mmap_aperture_allocate_aligned(manageable_aperture_t *aper,
					    void *address,
					    uint64_t size, uint64_t align)
{
	uint64_t guard_size;
	uint64_t alignment_size = PAGE_SIZE << aper->alignment_order;

	if (!aper->is_cpu_accessible) {
		pr_err("MMap Aperture must be CPU accessible\n");
		return NULL;
	}

	if (address) {
		void *addr;

#ifdef MAP_FIXED_NOREPLACE
		addr = mmap(address, size, PROT_NONE,
			MAP_ANONYMOUS | MAP_NORESERVE | MAP_PRIVATE | MAP_FIXED_NOREPLACE,
			-1, 0);
#else
		addr = mmap(address, size, PROT_NONE,
			MAP_ANONYMOUS | MAP_NORESERVE | MAP_PRIVATE,
			-1, 0);
#endif
		if (addr == MAP_FAILED) {
			pr_err("mmap failed: %s\n", strerror(errno));
			return NULL;
		}

#ifndef MAP_FIXED_NOREPLACE
		if (address != addr) {
			pr_err("mmap failed to return addr asked\n");
			munmap(addr, size);
			return NULL;
		}
#endif
		return addr;
	}

	/* Align big buffers to the next power-of-2. By default, the max alignment
	 * size is set to 2MB. This can be modified by the env variable
	 * HSA_MAX_VA_ALIGN. This variable sets the order of the alignment size as
	 * PAGE_SIZE * 2^HSA_MAX_VA_ALIGN. Setting HSA_MAX_VA_ALIGN = 18 (1GB),
	 * improves the time for memory allocation and mapping. But it might lose
	 * performance when GFX access it, specially for big allocations (>3GB).
	 */
	while (align < alignment_size && size >= (align << 1))
		align <<= 1;

	/* Add padding to guarantee proper alignment and leave guard
	 * pages on both sides
	 */
	guard_size = (uint64_t)aper->guard_pages * PAGE_SIZE;

	return hsakmt_mmap_allocate_aligned(PROT_NONE, MAP_ANONYMOUS | MAP_NORESERVE | MAP_PRIVATE,
				     size, align, guard_size, aper->base, aper->limit, -1);
}

static void mmap_aperture_release(manageable_aperture_t *aper,
				  void *addr, uint64_t size)
{
	if (!aper->is_cpu_accessible) {
		pr_err("MMap Aperture must be CPU accessible\n");
		return;
	}

	/* Reset NUMA policy */
	mbind(addr, size, MPOL_DEFAULT, NULL, 0, 0);

	/* Unmap memory */
	munmap(addr, size);
}

/* Wrapper functions to call aperture-specific VA management functions */
static void *aperture_allocate_area_aligned(manageable_aperture_t *app,
					    void *address,
					    uint64_t MemorySizeInBytes,
					    uint64_t align)
{
	return app->ops->allocate_area_aligned(app, address, MemorySizeInBytes, align ? align : app->align);
}
static void *aperture_allocate_area(manageable_aperture_t *app, void *address,
				    uint64_t MemorySizeInBytes)
{
	return app->ops->allocate_area_aligned(app, address, MemorySizeInBytes, app->align);
}
static void aperture_release_area(manageable_aperture_t *app, void *address,
				  uint64_t MemorySizeInBytes)
{
	app->ops->release_area(app, address, MemorySizeInBytes);
}

/* returns 0 on success. Assumes, that fmm_mutex is locked on entry */
static vm_object_t *aperture_allocate_object(manageable_aperture_t *app,
					     void *new_address,
					     uint64_t handle,
					     uint64_t MemorySizeInBytes,
					     HsaMemFlags mflags)
{
	vm_object_t *new_object;

	/* Allocate new object */
	new_object = vm_create_and_init_object(new_address,
					       MemorySizeInBytes,
					       handle, mflags);
	if (!new_object)
		return NULL;

	hsakmt_rbtree_insert(&app->tree, &new_object->node);

	return new_object;
}

static int32_t gpu_mem_find_by_gpu_id(struct hsa_kfd_fmm_context *fmm_ctx, uint32_t gpu_id)
{
	uint32_t i;

	for (i = 0 ; i < fmm_ctx->gpu_mem_count ; i++)
		if (fmm_ctx->gpu_mem[i].gpu_id == gpu_id)
			return i;

	return -1;
}

static int32_t gpu_mem_find_by_node_id(struct hsa_kfd_fmm_context *fmm_ctx, uint32_t node_id)
{
	uint32_t i;

	for (i = 0 ; i < fmm_ctx->gpu_mem_count ; i++)
		if (fmm_ctx->gpu_mem[i].node_id == node_id)
			return i;

	return -1;
}

static manageable_aperture_t *fmm_get_aperture(struct hsa_kfd_fmm_context *fmm_ctx, HsaApertureInfo info)
{
	switch (info.type) {
	case HSA_APERTURE_DGPU:
		return fmm_ctx->svm.dgpu_aperture;
	case HSA_APERTURE_DGPU_ALT:
		return fmm_ctx->svm.dgpu_alt_aperture;
	case HSA_APERTURE_GPUVM:
		return &fmm_ctx->gpu_mem[info.idx].gpuvm_aperture;
	case HSA_APERTURE_CPUVM:
		return &fmm_ctx->cpuvm_aperture;
	case HSA_APERTURE_MEMHANDLE:
		return &fmm_ctx->mem_handle_aperture;
	default:
		return NULL;
	}
}

static gpu_mem_t *fmm_is_scratch_aperture(struct hsa_kfd_fmm_context *fmm_ctx, const void *address)
{
	uint32_t i;

	for (i = 0; i < fmm_ctx->gpu_mem_count; i++) {
		if (fmm_ctx->gpu_mem[i].gpu_id == NON_VALID_GPU_ID)
			continue;

		if ((address >= fmm_ctx->gpu_mem[i].scratch_physical.base) &&
			(address <= fmm_ctx->gpu_mem[i].scratch_physical.limit))
			return &fmm_ctx->gpu_mem[i];

	}
	return NULL;
}

static manageable_aperture_t *fmm_find_aperture(struct hsa_kfd_fmm_context *fmm_ctx,
						const void *address,
						HsaApertureInfo *info)
{
	manageable_aperture_t *aperture = NULL;
	uint32_t i;
	HsaApertureInfo _info = { .type = HSA_APERTURE_UNSUPPORTED, .idx = 0};
	gpu_mem_t *gpu_mem_ptr = NULL;

	if ((address >= fmm_ctx->mem_handle_aperture.base) &&
		(address <= fmm_ctx->mem_handle_aperture.limit)){

		aperture = &fmm_ctx->mem_handle_aperture;
		_info.type = HSA_APERTURE_MEMHANDLE;

	} else if (hsakmt_is_dgpu) {
		if (address >= fmm_ctx->svm.dgpu_aperture->base &&
			address <= fmm_ctx->svm.dgpu_aperture->limit) {

			gpu_mem_ptr = fmm_is_scratch_aperture(fmm_ctx, address);
			if (gpu_mem_ptr) {
				aperture = &gpu_mem_ptr->scratch_physical;
			} else {
				aperture = fmm_ctx->svm.dgpu_aperture;
				_info.type = HSA_APERTURE_DGPU;
			}
		} else if (address >= fmm_ctx->svm.dgpu_alt_aperture->base &&
			address <= fmm_ctx->svm.dgpu_alt_aperture->limit) {
			aperture = fmm_ctx->svm.dgpu_alt_aperture;
			_info.type = HSA_APERTURE_DGPU_ALT;
		} else {
			/* Not in SVM, it can be system memory registered by userptr */
			aperture = fmm_ctx->svm.dgpu_aperture;
			_info.type = HSA_APERTURE_DGPU;
		}
	} else { /* APU */
		if (address >= fmm_ctx->svm.dgpu_aperture->base && address <= fmm_ctx->svm.dgpu_aperture->limit) {
			aperture = fmm_ctx->svm.dgpu_aperture;
			_info.type = HSA_APERTURE_DGPU;
		} else {
			/* gpuvm_aperture */
			for (i = 0; i < fmm_ctx->gpu_mem_count; i++) {
				if ((address >= fmm_ctx->gpu_mem[i].gpuvm_aperture.base) &&
					(address <= fmm_ctx->gpu_mem[i].gpuvm_aperture.limit)) {
					aperture = &fmm_ctx->gpu_mem[i].gpuvm_aperture;
					_info.type = HSA_APERTURE_GPUVM;
					_info.idx = i;
				}
			}
		}
		if (!aperture) {
			/* Not in GPUVM */
			aperture = &fmm_ctx->cpuvm_aperture;
			_info.type = HSA_APERTURE_CPUVM;
		}
	}

	if (info)
		*info = _info;

	return aperture;
}

static HsaMemFlags fmm_translate_ioc_to_hsa_flags(uint32_t ioc_flags)
{
	HsaMemFlags mflags = {0};

	if (!(ioc_flags & KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE))
		mflags.ui32.ReadOnly = 1;
	if (!(ioc_flags & KFD_IOC_ALLOC_MEM_FLAGS_COHERENT))
		mflags.ui32.CoarseGrain = 1;
	if (ioc_flags & KFD_IOC_ALLOC_MEM_FLAGS_EXT_COHERENT)
		mflags.ui32.ExtendedCoherent = 1;
	if (ioc_flags & KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC)
		mflags.ui32.HostAccess = 1;
	return mflags;
}

static HSAKMT_STATUS fmm_register_mem_svm_api(HsaKFDContext *ctx,
						  void *address,
					      uint64_t size, HsaMemFlags flags)
{
	struct kfd_ioctl_svm_args *args;
	size_t s_attr;
	HSAuint32 page_offset = (HSAuint64)address & (PAGE_SIZE-1);
	HSAuint64 aligned_addr = (HSAuint64)address - page_offset;
	HSAuint64 aligned_size = PAGE_ALIGN_UP(page_offset + size);
	struct hsa_kfd_fmm_context *fmm_ctx = hsakmt_kfdcontext_get_fmm_context(ctx);

	if (!fmm_ctx->first_gpu_mem)
		return HSAKMT_STATUS_ERROR;

	s_attr = 2 * sizeof(struct kfd_ioctl_svm_attribute);
	args = alloca(sizeof(*args) + s_attr);
	args->start_addr = aligned_addr;
	args->size = aligned_size;
	args->op = KFD_IOCTL_SVM_OP_SET_ATTR;
	args->nattr = 2;
	args->attrs[0].type = flags.ui32.CoarseGrain ?
			      HSA_SVM_ATTR_CLR_FLAGS : HSA_SVM_ATTR_SET_FLAGS;
	args->attrs[0].value = HSA_SVM_FLAG_COHERENT;
	args->attrs[1].type = flags.ui32.ExtendedCoherent ?
							HSA_SVM_ATTR_SET_FLAGS : HSA_SVM_ATTR_CLR_FLAGS;
	args->attrs[1].value = HSA_SVM_FLAG_EXT_COHERENT;
	pr_debug("Registering to SVM %p size: %ld\n", (void*)aligned_addr,
		 aligned_size);
	/* Driver does one copy_from_user, with extra attrs size */
	if (hsakmt_ioctl(ctx->fd, AMDKFD_IOC_SVM + (s_attr << _IOC_SIZESHIFT), args)) {
		pr_debug("op set range attrs failed %s\n", strerror(errno));
		return HSAKMT_STATUS_ERROR;
	}

	return HSAKMT_STATUS_SUCCESS;
}

static HSAKMT_STATUS fmm_map_mem_svm_api(HsaKFDContext *ctx,
					      void *address,
					      uint64_t size,
					      uint32_t *nodes_to_map,
					      uint32_t nodes_array_size)
{
	struct kfd_ioctl_svm_args *args;
	size_t s_attr;
	uint32_t i, nattr;
	struct hsa_kfd_fmm_context *fmm_ctx = hsakmt_kfdcontext_get_fmm_context(ctx);

	if (!fmm_ctx->first_gpu_mem)
		return HSAKMT_STATUS_ERROR;

	nattr = nodes_array_size;
	s_attr = sizeof(struct kfd_ioctl_svm_attribute) * nattr;
	args = alloca(sizeof(*args) + s_attr);

	args->start_addr = (uint64_t)address;
	args->size = size;
	args->op = KFD_IOCTL_SVM_OP_SET_ATTR;
	args->nattr = nattr;
	for (i = 0; i < nodes_array_size; i++) {
		args->attrs[i].type = HSA_SVM_ATTR_ACCESS_IN_PLACE;
		args->attrs[i].value = nodes_to_map[i];
	}
	/* Driver does one copy_from_user, with extra attrs size */
	if (hsakmt_ioctl(ctx->fd, AMDKFD_IOC_SVM + (s_attr << _IOC_SIZESHIFT), args)) {
		pr_debug("op set range attrs failed %s\n", strerror(errno));
		return HSAKMT_STATUS_ERROR;
	}

	return HSAKMT_STATUS_SUCCESS;
}

/* After allocating the memory, return the vm_object created for this memory.
 * Return NULL if any failure.
 */
static vm_object_t *fmm_allocate_memory_object(HsaKFDContext *ctx,
						uint32_t gpu_id, void *mem,
						uint64_t MemorySizeInBytes,
						manageable_aperture_t *aperture,
						uint64_t *mmap_offset,
						uint32_t ioc_flags)
{
	struct kfd_ioctl_alloc_memory_of_gpu_args args = {0};
	struct kfd_ioctl_free_memory_of_gpu_args free_args = {0};
	vm_object_t *vm_obj = NULL;
	HsaMemFlags mflags;
	uint64_t offset = 0, total_size, size;
	struct hsa_kfd_fmm_context *fmm_ctx = hsakmt_kfdcontext_get_fmm_context(ctx);

	if (!mem)
		return NULL;

	/* Allocate memory from amdkfd */
	args.gpu_id = gpu_id;

	args.flags = ioc_flags |
		KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
	args.va_addr = (uint64_t)mem;
	if (!hsakmt_is_dgpu &&
	    (ioc_flags & KFD_IOC_ALLOC_MEM_FLAGS_VRAM))
		args.va_addr = VOID_PTRS_SUB(mem, aperture->base);

	/* if allocate vram-only, use an invalid VA */
	if (aperture == &fmm_ctx->mem_handle_aperture)
		args.va_addr = 0;

	total_size = 0;
	/* Split to multiple buffers, if size is too big */
	if (ioc_flags & KFD_IOC_ALLOC_MEM_FLAGS_USERPTR) {
		size = MemorySizeInBytes < BIGGEST_SINGLE_BUF_SIZE ?
			MemorySizeInBytes : BIGGEST_SINGLE_BUF_SIZE;
		offset = *mmap_offset;
		args.mmap_offset = *mmap_offset;
	} else {
		size = MemorySizeInBytes;
	}

	mflags = fmm_translate_ioc_to_hsa_flags(ioc_flags);

	do {
		args.size = size;

		if (hsakmt_ioctl(ctx->fd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &args))
			goto err_hsakmt_ioctl_failed;

		/* Allocate object */
		if (!vm_obj) {
			pthread_mutex_lock(&aperture->fmm_mutex);
			vm_obj = aperture_allocate_object(aperture, mem, args.handle,
					MemorySizeInBytes, mflags);

			pthread_mutex_unlock(&aperture->fmm_mutex);
			if (!vm_obj)
				goto err_object_allocation_failed;

			if (mmap_offset)
				*mmap_offset = args.mmap_offset;
		} else {
			vm_obj->handles[vm_obj->handle_num++] = args.handle;
		}

		args.va_addr += size;
		offset += size;

		if (ioc_flags & KFD_IOC_ALLOC_MEM_FLAGS_USERPTR)
			args.mmap_offset = offset;

		total_size += size;
		if (total_size + BIGGEST_SINGLE_BUF_SIZE > MemorySizeInBytes)
			size = MemorySizeInBytes - total_size;
		else
			size = BIGGEST_SINGLE_BUF_SIZE;
	} while (total_size < MemorySizeInBytes);

	return vm_obj;

err_object_allocation_failed:
	free_args.handle = args.handle;
	if (hsakmt_ioctl(ctx->fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free_args)) {
		pr_err("Failed to free GPU memory with handle: 0x%llx\n", free_args.handle);
	}
err_hsakmt_ioctl_failed:
	if (vm_obj) {
		do {
			free_args.handle = vm_obj->handles[--vm_obj->handle_num];
			if (hsakmt_ioctl(ctx->fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free_args))
				pr_err("Failed to free GPU memory with handle: 0x%llx\n", free_args.handle);
		} while (vm_obj->handle_num);
		pthread_mutex_lock(&aperture->fmm_mutex);
		vm_remove_object(aperture, vm_obj);
		pthread_mutex_unlock(&aperture->fmm_mutex);
	}
	return NULL;
}

#ifdef DEBUG_PRINT_APERTURE
static void aperture_print(aperture_t *app)
{
	pr_info("\t Base: %p\n", app->base);
	pr_info("\t Limit: %p\n", app->limit);
}

static void manageable_aperture_print(manageable_aperture_t *app)
{
	vm_area_t *cur = app->vm_ranges;
	rbtree_node_t *n = rbtree_node_any(&app->tree, LEFT);
	vm_object_t *object;

	pr_info("\t Base: %p\n", app->base);
	pr_info("\t Limit: %p\n", app->limit);
	pr_info("\t Ranges:\n");
	while (cur) {
		pr_info("\t\t Range [%p - %p]\n", cur->start, cur->end);
		cur = cur->next;
	};
	pr_info("\t Objects:\n");
	while (n) {
		object = vm_object_entry(n, 0);
		pr_info("\t\t Object [%p - %" PRIu64 "]\n",
				object->start, object->size);
		n = hsakmt_rbtree_next(&app->tree, n);
	}
}

void hsakmt_fmm_print(HsaKFDContext *ctx, uint32_t gpu_id)
{
	struct hsa_kfd_fmm_context *fmm_ctx = hsakmt_kfdcontext_get_fmm_context(ctx);
	int32_t gpu_mem_id = gpu_mem_find_by_gpu_id(fmm_ctx, gpu_id);

	if (gpu_mem_id >= 0) { /* Found */
		pr_info("LDS aperture:\n");
		aperture_print(&fmm_ctx->gpu_mem[gpu_mem_id].lds_aperture);
		pr_info("GPUVM aperture:\n");
		manageable_aperture_print(&fmm_ctx->gpu_mem[gpu_mem_id].gpuvm_aperture);
		pr_info("Scratch aperture:\n");
		aperture_print(&fmm_ctx->gpu_mem[gpu_mem_id].scratch_aperture);
		pr_info("Scratch backing memory:\n");
		manageable_aperture_print(&fmm_ctx->gpu_mem[gpu_mem_id].scratch_physical);
	}

	pr_info("dGPU aperture:\n");
	manageable_aperture_print(fmm_ctx->svm.dgpu_aperture);
	pr_info("dGPU alt aperture:\n");
	if (fmm_ctx->svm.dgpu_aperture == fmm_ctx->svm.dgpu_alt_aperture)
		pr_info("\t Alias of dGPU aperture\n");
	else
		manageable_aperture_print(fmm_ctx->svm.dgpu_alt_aperture);
}
#else
void hsakmt_fmm_print(HsaKFDContext *ctx, uint32_t gpu_id)
{
}
#endif

/* vm_find_object - Find a VM object in any aperture
 *
 * @addr: VM address of the object
 * @size: size of the object, 0 means "don't care",
 *        UINT64_MAX means addr can match any address within the object
 * @out_aper: Aperture where the object was found
 *
 * Returns a pointer to the object if found, NULL otherwise. If an
 * object is found, this function returns with the
 * (*out_aper)->fmm_mutex locked.
 */
static vm_object_t *vm_find_object(struct hsa_kfd_fmm_context *fmm_ctx,
				   const void *addr, uint64_t size,
				   manageable_aperture_t **out_aper)
{
	manageable_aperture_t *aper = NULL;
	bool range = (size == UINT64_MAX);
	bool userptr = false;
	vm_object_t *obj = NULL;
	uint32_t i;

	for (i = 0; i < fmm_ctx->gpu_mem_count; i++)
		if (fmm_ctx->gpu_mem[i].gpu_id != NON_VALID_GPU_ID &&
		    addr >= fmm_ctx->gpu_mem[i].gpuvm_aperture.base &&
		    addr <= fmm_ctx->gpu_mem[i].gpuvm_aperture.limit) {
			aper = &fmm_ctx->gpu_mem[i].gpuvm_aperture;
			break;
		}

	if (!aper) {
		if ((addr >= fmm_ctx->mem_handle_aperture.base) &&
			 (addr <= fmm_ctx->mem_handle_aperture.limit)){
			 aper = &fmm_ctx->mem_handle_aperture;
		}
	}

	if (!aper) {
		if (!fmm_ctx->svm.dgpu_aperture)
			goto no_svm;

		if ((addr >= fmm_ctx->svm.dgpu_aperture->base) &&
		    (addr <= fmm_ctx->svm.dgpu_aperture->limit))
			aper = fmm_ctx->svm.dgpu_aperture;
		else if ((addr >= fmm_ctx->svm.dgpu_alt_aperture->base) &&
			 (addr <= fmm_ctx->svm.dgpu_alt_aperture->limit))
			aper = fmm_ctx->svm.dgpu_alt_aperture;
		else {
			aper = fmm_ctx->svm.dgpu_aperture;
			userptr = true;
		}
	}

	pthread_mutex_lock(&aper->fmm_mutex);
	if (range) {
		/* mmap_apertures can have userptrs in them. Try to
		 * look up addresses as userptrs first to sort out any
		 * ambiguity of multiple overlapping mappings at
		 * different GPU addresses.
		 */
		if (userptr || aper->ops == &mmap_aperture_ops)
			obj = vm_find_object_by_userptr_range(aper, addr);
		if (!obj && !userptr)
			obj = vm_find_object_by_address_range(aper, addr);
	} else {
		if (userptr || aper->ops == &mmap_aperture_ops)
			obj = vm_find_object_by_userptr(aper, addr, size);
		if (!obj && !userptr) {
			long page_offset = (long)addr & (PAGE_SIZE-1);
			const void *page_addr = (const uint8_t *)addr - page_offset;

			obj = vm_find_object_by_address(aper, page_addr, 0);
			/* If we find a userptr here, it's a match on
			 * the aligned GPU address. Make sure that the
			 * page offset and size match too.
			 */
			if (obj && obj->userptr &&
			    (((long)obj->userptr & (PAGE_SIZE - 1)) != page_offset ||
			     (size && size != obj->userptr_size)))
				obj = NULL;
		}
	}

no_svm:
	if (!obj && !hsakmt_is_dgpu) {
		/* On APUs try finding it in the CPUVM aperture */
		if (aper)
			pthread_mutex_unlock(&aper->fmm_mutex);

		aper = &fmm_ctx->cpuvm_aperture;

		pthread_mutex_lock(&aper->fmm_mutex);
		if (range)
			obj = vm_find_object_by_address_range(aper, addr);
		else
			obj = vm_find_object_by_address(aper, addr, 0);
	}

	if (obj) {
		*out_aper = aper;
		return obj;
	}

	if (aper)
		pthread_mutex_unlock(&aper->fmm_mutex);
	return NULL;
}

static HSAuint8 fmm_check_user_memory(const void *addr, HSAuint64 size)
{
	volatile const HSAuint8 *ptr = addr;
	volatile const HSAuint8 *end = ptr + size;
	HSAuint8 sum = 0;

	/* Access every page in the buffer to make sure the mapping is
	 * valid. If it's not, it will die with a segfault that's easy
	 * to debug.
	 */
	for (; ptr < end; ptr = (void *)PAGE_ALIGN_UP(ptr + 1))
		sum += *ptr;

	return sum;
}

static void fmm_release_scratch(HsaKFDContext *ctx, uint32_t gpu_id)
{
	int32_t gpu_mem_id;
	uint64_t size;
	vm_object_t *obj;
	manageable_aperture_t *aperture;
	rbtree_node_t *n;
	struct hsa_kfd_fmm_context *fmm_ctx = hsakmt_kfdcontext_get_fmm_context(ctx);

	gpu_mem_id = gpu_mem_find_by_gpu_id(fmm_ctx, gpu_id);
	if (gpu_mem_id < 0)
		return;

	aperture = &fmm_ctx->gpu_mem[gpu_mem_id].scratch_physical;

	size = VOID_PTRS_SUB(aperture->limit, aperture->base) + 1;

	if (hsakmt_is_dgpu) {
		/* unmap and remove all remaining objects */
		pthread_mutex_lock(&aperture->fmm_mutex);
		while ((n = rbtree_node_any(&aperture->tree, MID))) {
			obj = vm_object_entry(n, 0);

			void *obj_addr = obj->start;

			pthread_mutex_unlock(&aperture->fmm_mutex);

			_fmm_unmap_from_gpu_scratch(ctx, gpu_id, aperture, obj_addr);

			pthread_mutex_lock(&aperture->fmm_mutex);
		}
		pthread_mutex_unlock(&aperture->fmm_mutex);

		/* release address space */
		pthread_mutex_lock(&fmm_ctx->svm.dgpu_aperture->fmm_mutex);
		aperture_release_area(fmm_ctx->svm.dgpu_aperture,
				      fmm_ctx->gpu_mem[gpu_mem_id].scratch_physical.base,
				      size);
		pthread_mutex_unlock(&fmm_ctx->svm.dgpu_aperture->fmm_mutex);
	} else
		/* release address space */
		munmap(fmm_ctx->gpu_mem[gpu_mem_id].scratch_physical.base, size);

	/* invalidate scratch backing aperture */
	fmm_ctx->gpu_mem[gpu_mem_id].scratch_physical.base = NULL;
	fmm_ctx->gpu_mem[gpu_mem_id].scratch_physical.limit = NULL;
}

static uint32_t fmm_translate_hsa_to_ioc_flags(HsaMemFlags flags)
{
	uint32_t ioc_flags = 0;

	if (flags.ui32.AQLQueueMemory)
		ioc_flags |= (KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM |
			      KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED);
	if (!flags.ui32.ReadOnly)
		ioc_flags |= KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
	if (flags.ui32.ExecuteAccess)
		ioc_flags |= KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE;
	return ioc_flags;
}

#define SCRATCH_ALIGN 0x10000
void *hsakmt_fmm_allocate_scratch(HsaKFDContext *ctx,
			uint32_t gpu_id, void *address, uint64_t MemorySizeInBytes)
{
	manageable_aperture_t *aperture_phy;
	struct kfd_ioctl_set_scratch_backing_va_args args = {0};
	int32_t gpu_mem_id;
	void *mem = NULL;
	uint64_t aligned_size = ALIGN_UP(MemorySizeInBytes, SCRATCH_ALIGN);
	struct hsa_kfd_fmm_context *fmm_ctx = hsakmt_kfdcontext_get_fmm_context(ctx);

	/* Retrieve gpu_mem id according to gpu_id */
	gpu_mem_id = gpu_mem_find_by_gpu_id(fmm_ctx, gpu_id);
	if (gpu_mem_id < 0)
		return NULL;

	aperture_phy = &fmm_ctx->gpu_mem[gpu_mem_id].scratch_physical;
	if (aperture_phy->base || aperture_phy->limit)
		/* Scratch was already allocated for this GPU */
		return NULL;

	/* Allocate address space for scratch backing, 64KB aligned */
	if (hsakmt_is_dgpu) {
		pthread_mutex_lock(&fmm_ctx->svm.dgpu_aperture->fmm_mutex);
		mem = aperture_allocate_area_aligned(
			fmm_ctx->svm.dgpu_aperture, address,
			aligned_size, SCRATCH_ALIGN);
		pthread_mutex_unlock(&fmm_ctx->svm.dgpu_aperture->fmm_mutex);
	} else {
		if (address)
			return NULL;

		mem = hsakmt_mmap_allocate_aligned(PROT_READ | PROT_WRITE,
					    MAP_PRIVATE | MAP_ANONYMOUS,
					    aligned_size, SCRATCH_ALIGN, 0,
					    0, (void *)LONG_MAX, -1);
	}

	/* Remember scratch backing aperture for later */
	aperture_phy->base = mem;
	aperture_phy->limit = VOID_PTR_ADD(mem, aligned_size-1);
	aperture_phy->is_cpu_accessible = true;

	/* Program SH_HIDDEN_PRIVATE_BASE */
	args.gpu_id = gpu_id;
	args.va_addr = ((uint64_t)mem) >> 16;

	if (hsakmt_ioctl(ctx->fd, AMDKFD_IOC_SET_SCRATCH_BACKING_VA, &args)) {
		fmm_release_scratch(ctx, gpu_id);
		return NULL;
	}

	return mem;
}

static void *__fmm_allocate_device(HsaKFDContext *ctx,
		uint32_t gpu_id, void *address, uint64_t MemorySizeInBytes,
		manageable_aperture_t *aperture, uint64_t *mmap_offset,
		uint32_t ioc_flags, uint64_t alignment, vm_object_t **vm_obj)
{
	void *mem = NULL;
	vm_object_t *obj;

	/* Check that aperture is properly initialized/supported */
	if (!aperture_is_valid(aperture->base, aperture->limit))
		return NULL;

	/* Allocate address space */
	pthread_mutex_lock(&aperture->fmm_mutex);
	mem = aperture_allocate_area_aligned(aperture, address, MemorySizeInBytes, alignment);
	pthread_mutex_unlock(&aperture->fmm_mutex);

	if (!mem)
		return NULL;
	/*
	 * Now that we have the area reserved, allocate memory in the device
	 * itself
	 */
	obj = fmm_allocate_memory_object(ctx, gpu_id, mem,
			MemorySizeInBytes, aperture, mmap_offset, ioc_flags);
	if (!obj) {
		/*
		 * allocation of memory in device failed.
		 * Release region in aperture
		 */
		pthread_mutex_lock(&aperture->fmm_mutex);
		aperture_release_area(aperture, mem, MemorySizeInBytes);
		pthread_mutex_unlock(&aperture->fmm_mutex);

		/* Assign NULL to mem to indicate failure to calling function */
		mem = NULL;
	}
	if (vm_obj)
		*vm_obj = obj;

	return mem;
}

static void *fmm_map_to_cpu(void *mem, uint64_t size, bool host_access,
			    int fd, uint64_t mmap_offset) {
	int flag = MAP_SHARED | MAP_FIXED;
	int prot = host_access ? PROT_READ | PROT_WRITE : PROT_NONE;
	void *ret = mmap(mem, size, prot, flag, fd, mmap_offset);

	if (ret != MAP_FAILED)
		/* This madvise() call is needed to avoid additional references
		 * to mapped BOs in child processes that can prevent freeing
		 * memory in the parent process and lead to out-of-memory
		 * conditions.
		 */
		madvise(mem, size, MADV_DONTFORK);

	return ret;
}

static void *fmm_allocate_va(uint32_t gpu_id, void *address, uint64_t size,
			manageable_aperture_t *aperture, uint64_t alignment, HsaMemFlags mflags)
{
	void *mem = NULL;
	vm_object_t *vm_obj = NULL;

	/* Check aperture is properly initialized/supported */
	if (!aperture_is_valid(aperture->base, aperture->limit))
		return NULL;

	/* Allocate address space */
	pthread_mutex_lock(&aperture->fmm_mutex);
	mem = aperture_allocate_area_aligned(aperture, address, size, alignment);

	if (mem) {
		/* Assign handle 0 to vm_obj since no memory allocated yet */
		vm_obj = aperture_allocate_object(aperture, mem, 0, size, mflags);
		if (!vm_obj) {
			aperture_release_area(aperture, mem, size);
			mem = NULL;
		}
		/* Set node_id to 0 for OnlyAddress */
		vm_obj->node_id = 0;
	}

	pthread_mutex_unlock(&aperture->fmm_mutex);

	return mem;
}

/* use udmabuf driver to allocate buf */
static void* udmabuf_allocation(HsaKFDContext *ctx,
                               uint32_t gpu_id, uint32_t node_id, uint64_t size,
                               manageable_aperture_t *aperture, uint64_t alignment,
                               HsaMemFlags mflags, vm_object_t** vm_obj)
{
	struct kfd_ioctl_import_dmabuf_args importArgs = {0};
	int memfd, dmabuf_fd;
	long long node_size, free_size;
	struct udmabuf_create create;
	uint64_t alignment_size;
	uint32_t numa_node_id;
	uint64_t guard_size;
	void *mem;
	int ret;

	dmabuf_fd = -1;
	memfd = -1;

	*vm_obj = NULL;

	memfd = memfd_create("thunk_memfd", MFD_ALLOW_SEALING);
	if (memfd == -1) {
		pr_debug("running kernel does not support memfd\n");
		return NULL;
	}

	if (ftruncate(memfd, size) == -1) {
		pr_debug("ftruncate fail\n");
		goto error_release_memfd;
	}
	pr_debug("PID: %jd; fd: %d; /proc/%jd/fd/%d\n",
               (intmax_t) getpid(), memfd, (intmax_t) getpid(), memfd);

	if (fcntl(memfd, F_ADD_SEALS, F_SEAL_SHRINK | F_SEAL_GROW) < 0) {
		pr_debug("fcntl fail %s\n", strerror(errno));
		goto error_release_memfd;
	}

	alignment_size = PAGE_SIZE << aperture->alignment_order;
	alignment = alignment ? alignment : aperture->align;
	while (alignment < alignment_size && size >= (alignment << 1))
		alignment <<= 1;

	guard_size = (uint64_t)aperture->guard_pages * PAGE_SIZE;

	mem = hsakmt_mmap_allocate_aligned(PROT_WRITE | PROT_READ, MAP_NORESERVE | MAP_SHARED,
					  size, alignment, guard_size, aperture->base, aperture->limit, memfd);
	if (!mem)
		goto error_release_memfd;

	/* set madvise flags to HUGEPAGE if allocate more than 2MB */
	if (size >= (2 * 1024 * 1024))
		madvise(mem, size, MADV_HUGEPAGE);

	/* always bind to numa node */
	mflags.ui32.NoSubstitute = 1;
	/* Bind to NUMA node */
	/* node_id is gpu id, get closed numa id */
	numa_node_id = hsakmt_get_direct_link_cpu(ctx, node_id);
	if (bind_mem_to_numa(numa_node_id, mem, size, mflags))
		goto error_release_aperture;

	node_size = numa_node_size64(numa_node_id, &free_size);
	pr_debug("udmabuf_allocation: numa_node_id %u, node_size %lld, free_size %lld\n",
		numa_node_id, node_size, free_size);
	/* compare free size at numa_node_id with size */
	if ((uint64_t)free_size < size) {
		pr_debug("udmabuf_allocation: has no enough ram on numa_node_id %u, node_size %lld, free_size %lld\n",
			numa_node_id, node_size, free_size);
		goto error_release_aperture;
	}

	create.memfd = memfd;
	create.flags = UDMABUF_FLAGS_CLOEXEC;
	create.offset = 0;
	create.size = size;
	dmabuf_fd = ioctl(hsakmt_udmabuf_dev_fd, UDMABUF_CREATE, &create);

	if (dmabuf_fd < 0) {
		pr_debug("ioctl UDMABUF_CREATE failed\n");
		goto error_release_aperture;
	}

	importArgs.va_addr = (uint64_t)mem;
	importArgs.gpu_id = gpu_id;
	importArgs.dmabuf_fd = dmabuf_fd;

	ret = hsakmt_ioctl(ctx->fd, AMDKFD_IOC_IMPORT_DMABUF, (void *)&importArgs);
	if (ret) {
		pr_debug("ioctl AMDKFD_IOC_IMPORT_DMABUF failed\n, ret 0x%x", ret);
		goto error_release_dmabuf;
	}

	/* Allocate object */
	pthread_mutex_lock(&aperture->fmm_mutex);
	*vm_obj = aperture_allocate_object(aperture, mem, importArgs.handle,
                                          size, mflags);
	pthread_mutex_unlock(&aperture->fmm_mutex);

	if (*vm_obj == NULL)
		goto error_release_dmabuf;

	/* after import udmabuf into kfd driver close dmabuf_fd
	 * as kfd driver holds the dmabuf
	 */
	close(dmabuf_fd);
	close(memfd);

	return mem;

error_release_dmabuf:
	close(dmabuf_fd);
error_release_aperture:
	aperture_release_area(aperture, mem, size);
error_release_memfd:
	close(memfd);

	return NULL;
}

void *hsakmt_fmm_allocate_device(HsaKFDContext *ctx,
			  uint32_t gpu_id, uint32_t node_id, void *address,
			  uint64_t MemorySizeInBytes, uint64_t alignment, HsaMemFlags mflags)
{
	manageable_aperture_t *aperture;
	int32_t gpu_mem_id;
	uint32_t ioc_flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM;
	uint64_t size, mmap_offset;
	void *mem;
	vm_object_t *vm_obj = NULL;
	struct hsa_kfd_fmm_context *fmm_ctx = hsakmt_kfdcontext_get_fmm_context(ctx);

	/* Retrieve gpu_mem id according to gpu_id */
	gpu_mem_id = gpu_mem_find_by_gpu_id(fmm_ctx, gpu_id);
	if (gpu_mem_id < 0)
		return NULL;

	size = MemorySizeInBytes;

	if (mflags.ui32.HostAccess)
		ioc_flags |= KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;

	ioc_flags |= fmm_translate_hsa_to_ioc_flags(mflags);

	if (hsakmt_topology_is_svm_needed(fmm_ctx->gpu_mem[gpu_mem_id].EngineId)) {
		aperture = fmm_ctx->svm.dgpu_aperture;
		if (mflags.ui32.AQLQueueMemory)
			size = MemorySizeInBytes * 2;
	} else {
		aperture = &fmm_ctx->gpu_mem[gpu_mem_id].gpuvm_aperture;
	}

	/* special case for va allocation without vram alloc */
	if (mflags.ui32.OnlyAddress)
		return fmm_allocate_va(gpu_id, address, size, aperture, alignment, mflags);

	/* special case for vram allocation without addr */
	if(mflags.ui32.NoAddress)
		aperture = &fmm_ctx->mem_handle_aperture;

	if (!mflags.ui32.CoarseGrain || fmm_ctx->svm.disable_cache)
		ioc_flags |= KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;

	if (mflags.ui32.Uncached || fmm_ctx->svm.disable_cache)
		ioc_flags |= KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;

	if (mflags.ui32.ExtendedCoherent)
		ioc_flags |= KFD_IOC_ALLOC_MEM_FLAGS_EXT_COHERENT;

	if (mflags.ui32.Contiguous)
		ioc_flags |= KFD_IOC_ALLOC_MEM_FLAGS_CONTIGUOUS_BEST_EFFORT;

	mem = NULL;
	if (hsakmt_udmabuf_dev_fd > 0 && aperture == fmm_ctx->svm.dgpu_aperture
		 && hsakmt_device_is_apu_by_node_id(ctx, node_id)
		 && aperture->ops == &mmap_aperture_ops) {
		mem  = udmabuf_allocation(ctx, gpu_id, node_id, size, aperture, alignment,
                                        mflags, &vm_obj);
		pr_debug("udmabuf_allocation mem %p\n", mem);
		if (!mem)
			pr_debug("udmabuf_allocation allocation fail\n");
	}

	/* env HSA_USE_UDMABUF not set, or not apu, or cannot use udmabuf,
	 * fall back to use device driver to allocate memory
	 */
	if (!mem) {
		mem = __fmm_allocate_device(ctx,
					   gpu_id, address, size, aperture, &mmap_offset,
					   ioc_flags, alignment, &vm_obj);

		/* if alloc vram-only not mmap to cpu vm since no va */
		if (mem && !mflags.ui32.NoAddress) {
			void *ret = fmm_map_to_cpu(mem, MemorySizeInBytes,
					   mflags.ui32.HostAccess,
					   fmm_ctx->gpu_mem[gpu_mem_id].drm_render_fd,
					   mmap_offset);

			if (ret == MAP_FAILED) {
				__fmm_release(ctx, vm_obj, aperture);
				return NULL;
			}
#ifdef SANITIZER_AMDGPU
			if (vm_obj) {
				vm_obj->mmap_flags = mflags.ui32.HostAccess ? PROT_READ | PROT_WRITE : PROT_NONE;
				vm_obj->mmap_fd = fmm_ctx->gpu_mem[gpu_mem_id].drm_render_fd;
				vm_obj->mmap_offset = mmap_offset;
			}
#endif
		}
	}

	if (mem && vm_obj) {
		pthread_mutex_lock(&aperture->fmm_mutex);
		/* Store memory allocation flags, not ioc flags */
		 vm_obj->mflags = mflags;
		 hsakmt_gpuid_to_nodeid(ctx, gpu_id, &vm_obj->node_id);
		 pthread_mutex_unlock(&aperture->fmm_mutex);

	}

	return mem;
}

void *hsakmt_fmm_allocate_doorbell(HsaKFDContext *ctx,
				uint32_t gpu_id, uint64_t MemorySizeInBytes,
			    uint64_t doorbell_mmap_offset)
{
	manageable_aperture_t *aperture;
	int32_t gpu_mem_id;
	uint32_t ioc_flags;
	void *mem;
	vm_object_t *vm_obj = NULL;
	struct hsa_kfd_fmm_context *fmm_ctx = hsakmt_kfdcontext_get_fmm_context(ctx);

	/* Retrieve gpu_mem id according to gpu_id */
	gpu_mem_id = gpu_mem_find_by_gpu_id(fmm_ctx, gpu_id);
	if (gpu_mem_id < 0)
		return NULL;

	/* Use fine-grained aperture */
	aperture = fmm_ctx->svm.dgpu_alt_aperture;
	ioc_flags = KFD_IOC_ALLOC_MEM_FLAGS_DOORBELL |
		    KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
		    KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;

	mem = __fmm_allocate_device(ctx, gpu_id, NULL, MemorySizeInBytes,
						aperture, NULL, ioc_flags, 0, &vm_obj);

	if (mem && vm_obj) {
		HsaMemFlags mflags;

		/* Cook up some flags for storing in the VM object */
		mflags.Value = 0;
		mflags.ui32.NonPaged = 1;
		mflags.ui32.HostAccess = 1;

		pthread_mutex_lock(&aperture->fmm_mutex);
		vm_obj->mflags = mflags;
		hsakmt_gpuid_to_nodeid(ctx, gpu_id, &vm_obj->node_id);
		pthread_mutex_unlock(&aperture->fmm_mutex);
	}

	if (mem) {
		void *ret = mmap(mem, MemorySizeInBytes,
				 PROT_READ | PROT_WRITE,
				 MAP_SHARED | MAP_FIXED, ctx->fd,
				 doorbell_mmap_offset);
		if (ret == MAP_FAILED) {
			__fmm_release(ctx, vm_obj, aperture);
			return NULL;
		}
	}

	return mem;
}

static void *fmm_allocate_host_cpu(HsaKFDContext *ctx, void *address, uint64_t MemorySizeInBytes,
				HsaMemFlags mflags)
{
	void *mem = NULL;
	vm_object_t *vm_obj;
	int mmap_prot = PROT_READ;
	struct hsa_kfd_fmm_context *fmm_ctx = hsakmt_kfdcontext_get_fmm_context(ctx);

	if (address)
		return NULL;

	if (mflags.ui32.ExecuteAccess)
		mmap_prot |= PROT_EXEC;

	if (!mflags.ui32.ReadOnly)
		mmap_prot |= PROT_WRITE;

	/* mmap will return a pointer with alignment equal to
	 * sysconf(_SC_PAGESIZE).
	 */
	mem = mmap(NULL, MemorySizeInBytes, mmap_prot,
			MAP_ANONYMOUS | MAP_PRIVATE, -1, 0);

	if (mem == MAP_FAILED)
		return NULL;

	pthread_mutex_lock(&fmm_ctx->cpuvm_aperture.fmm_mutex);
	vm_obj = aperture_allocate_object(&fmm_ctx->cpuvm_aperture, mem, 0,
				      MemorySizeInBytes, mflags);
	if (vm_obj)
		vm_obj->node_id = 0; /* APU systems only have one CPU node */
	pthread_mutex_unlock(&fmm_ctx->cpuvm_aperture.fmm_mutex);

	return mem;
}

static int bind_mem_to_numa(uint32_t numa_node_id, void *mem,
			    uint64_t SizeInBytes, HsaMemFlags mflags)
{
	int mode = MPOL_F_STATIC_NODES;
	struct bitmask *node_mask;
	int num_node;
	long r;

	pr_debug("%s mem %p flags 0x%x size 0x%lx node_id %u\n", __func__,
		mem, mflags.Value, SizeInBytes, numa_node_id);

	if (mflags.ui32.NoNUMABind || numa_available() == -1) {
		/* but need bind to a numa node */
		if (mflags.ui32.NoSubstitute)
			return -EFAULT;
		else
			return 0;
	}

	num_node = numa_max_node() + 1;

	/* Ignore binding requests to invalid nodes IDs */
	if (numa_node_id >= (unsigned)num_node || numa_node_id == INVALID_NODEID || num_node <= 1) {
		pr_warn("numa_node_id is out range: numa_node_id %u, num_node %d\n", numa_node_id, num_node);
		if (mflags.ui32.NoSubstitute)
			return -EFAULT;
		else
			return 0;
	}

	node_mask = numa_bitmask_alloc(num_node);
	if (!node_mask)
		return -ENOMEM;

#ifdef __PPC64__
	numa_bitmask_setbit(node_mask, numa_node_id * 8);
#else
	numa_bitmask_setbit(node_mask, numa_node_id);
#endif

	mode |= mflags.ui32.NoSubstitute ? MPOL_BIND : MPOL_PREFERRED;
	r = mbind(mem, SizeInBytes, mode, node_mask->maskp, num_node + 1, 0);
	numa_bitmask_free(node_mask);

	if (r) {
		/* If applcation is running inside docker, still return
		 * ok because docker seccomp blocks mbind by default,
		 * otherwise application cannot allocate system memory.
		 */
		if (errno == EPERM) {
			pr_err_once("mbind is blocked by seccomp\n");

			return 0;
		}

		/* Ignore mbind failure if no memory available on node */
		if (!mflags.ui32.NoSubstitute)
			return 0;

		pr_warn_once("Failed to set NUMA policy for %p: %s\n", mem,
			     strerror(errno));

		return -EFAULT;
	}

	return 0;
}

static void *fmm_allocate_host_gpu(HsaKFDContext *ctx,
				   uint32_t gpu_id, uint32_t node_id, void *address,
				   uint64_t MemorySizeInBytes,
				   uint64_t alignment, HsaMemFlags mflags)
{
	manageable_aperture_t *aperture;
	vm_object_t *vm_obj = NULL;
	uint64_t mmap_offset;
	int32_t gpu_drm_fd;
	uint32_t ioc_flags;
	uint32_t preferred_gpu_id;
	int gpu_mem_id = 0; /* default to first_gpu_mem */
	uint64_t size;
	void *mem;

	struct hsa_kfd_fmm_context *fmm_ctx = hsakmt_kfdcontext_get_fmm_context(ctx);
	if (!fmm_ctx->first_gpu_mem)
		return NULL;

	if (gpu_id) {
		gpu_mem_id = gpu_mem_find_by_gpu_id(fmm_ctx, gpu_id);
		if (gpu_mem_id < 0)
			return NULL;
	}

	preferred_gpu_id = fmm_ctx->gpu_mem[gpu_mem_id].gpu_id;
	gpu_drm_fd = fmm_ctx->gpu_mem[gpu_mem_id].drm_render_fd;

	size = MemorySizeInBytes;
	ioc_flags = 0;
	if (mflags.ui32.CoarseGrain)
		aperture = fmm_ctx->svm.dgpu_aperture;
	else
		aperture = fmm_ctx->svm.dgpu_alt_aperture; /* always coherent */

	if (!mflags.ui32.CoarseGrain || fmm_ctx->svm.disable_cache)
		ioc_flags |= KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;

	if (mflags.ui32.Uncached || fmm_ctx->svm.disable_cache)
		ioc_flags |= KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;

	if (mflags.ui32.ExtendedCoherent)
		ioc_flags |= KFD_IOC_ALLOC_MEM_FLAGS_EXT_COHERENT;

	ioc_flags |= fmm_translate_hsa_to_ioc_flags(mflags);

	if (mflags.ui32.AQLQueueMemory)
		size = MemorySizeInBytes * 2;

	/* special case for va allocation without real memory alloc */
	if (mflags.ui32.OnlyAddress)
		return fmm_allocate_va(gpu_id, address, size, aperture, alignment, mflags);

	/* Paged memory is allocated as a userptr mapping, non-paged
	 * memory is allocated from KFD
	 */
	if (!mflags.ui32.NonPaged && fmm_ctx->svm.userptr_for_paged_mem) {
		int advice = MADV_NORMAL;

		/* set madvise flags to HUGEPAGE always for 2MB pages */
		if (MemorySizeInBytes >= (2 * 1024 * 1024))
			advice = MADV_HUGEPAGE;

		/* Allocate address space */
		pthread_mutex_lock(&aperture->fmm_mutex);
		mem = aperture_allocate_area_aligned(aperture, address, size, alignment);
		pthread_mutex_unlock(&aperture->fmm_mutex);
		if (!mem)
			return NULL;

		/* Map anonymous pages */
		if (mmap(mem, MemorySizeInBytes, PROT_READ | PROT_WRITE,
			 MAP_ANONYMOUS | MAP_SHARED | MAP_FIXED, -1, 0)
		    == MAP_FAILED)
			goto out_release_area;

		/* Bind to NUMA node */
		if (bind_mem_to_numa(node_id, mem, MemorySizeInBytes, mflags))
			goto out_release_area;

		madvise(mem, MemorySizeInBytes, advice);

		/* Create userptr BO */
		mmap_offset = (uint64_t)mem;
		ioc_flags |= KFD_IOC_ALLOC_MEM_FLAGS_USERPTR;
		vm_obj = fmm_allocate_memory_object(ctx, preferred_gpu_id, mem, size,
						       aperture, &mmap_offset,
						       ioc_flags);
		if (!vm_obj)
			goto out_release_area;
	} else {
		ioc_flags |= KFD_IOC_ALLOC_MEM_FLAGS_GTT;
		mem =  __fmm_allocate_device(ctx, preferred_gpu_id, address, size, aperture,
					     &mmap_offset, ioc_flags, alignment, &vm_obj);

		if (mem && mflags.ui32.HostAccess) {
			void *ret = fmm_map_to_cpu(mem, MemorySizeInBytes,
						   mflags.ui32.HostAccess,
						   gpu_drm_fd, mmap_offset);

			if (ret == MAP_FAILED) {
				__fmm_release(ctx, vm_obj, aperture);
				return NULL;
			}
		}
    }

#ifdef SANITIZER_AMDGPU
		if (mem && vm_obj) {
			vm_obj->mmap_flags = mflags.ui32.HostAccess ? PROT_READ | PROT_WRITE : PROT_NONE;
			vm_obj->mmap_fd = gpu_drm_fd;
			vm_obj->mmap_offset = mmap_offset;
		}
#endif

	if (mem && vm_obj) {
		/* Store memory allocation flags, not ioc flags */
		pthread_mutex_lock(&aperture->fmm_mutex);
		vm_obj->mflags = mflags;
		vm_obj->node_id = node_id;
		pthread_mutex_unlock(&aperture->fmm_mutex);
	}

	return mem;

out_release_area:
	/* Release address space */
	pthread_mutex_lock(&aperture->fmm_mutex);
	if (mem) {
		aperture_release_area(aperture, mem, size);
	}
	pthread_mutex_unlock(&aperture->fmm_mutex);

	return NULL;
}

void *hsakmt_fmm_allocate_host(HsaKFDContext *ctx,
			uint32_t gpu_id, uint32_t node_id, void *address,
			uint64_t MemorySizeInBytes, uint64_t alignment, HsaMemFlags mflags)
{
	if (hsakmt_is_dgpu)
		return fmm_allocate_host_gpu(ctx, gpu_id, node_id, address, MemorySizeInBytes, alignment, mflags);

	if (alignment) {//Alignment not supported on non-dgpu
		pr_err("Non-default alignment not supported on non-dgpu\n");
		return NULL;
	}

	return fmm_allocate_host_cpu(ctx, address, MemorySizeInBytes, mflags);
}

static int __fmm_release(HsaKFDContext *ctx,
			vm_object_t *object, manageable_aperture_t *aperture)
{
	struct kfd_ioctl_free_memory_of_gpu_args args = {0};
	int ret = 0;
	uint32_t i;

	if (!object)
		return -EINVAL;

	pthread_mutex_lock(&aperture->fmm_mutex);

	if (object->userptr) {
		object->registration_count--;
		if (object->registration_count > 0) {
			pthread_mutex_unlock(&aperture->fmm_mutex);
			return 0;
		}
	}

	/* If memory is user memory and it's still GPU mapped, munmap
	 * would cause an eviction. If the restore happens quickly
	 * enough, restore would also fail with an error message. So
	 * free the BO before unmapping the pages.
	 */
	for (i = 0; i < object->handle_num; i++) {
		args.handle = object->handles[i];
		if (args.handle == 0)
			continue;
		if (hsakmt_ioctl(ctx->fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &args))
			ret = -errno;
	}

	if (ret)
		goto err_free_mem_failed;

	aperture_release_area(aperture, object->start, object->size);
	vm_remove_object(aperture, object);

err_free_mem_failed:
	pthread_mutex_unlock(&aperture->fmm_mutex);
	return ret;
}

HSAKMT_STATUS hsakmt_fmm_release(HsaKFDContext *ctx, void *address)
{
	manageable_aperture_t *aperture = NULL;
	vm_object_t *object = NULL;
	gpu_mem_t *gpu_mem_ptr = NULL;
	struct hsa_kfd_fmm_context *fmm_ctx = hsakmt_kfdcontext_get_fmm_context(ctx);

	/* Special handling for scratch memory */
	gpu_mem_ptr = fmm_is_scratch_aperture(fmm_ctx, address);
	if (gpu_mem_ptr) {
		fmm_release_scratch(ctx, gpu_mem_ptr->gpu_id);
		return HSAKMT_STATUS_SUCCESS;
	}

	object = vm_find_object(fmm_ctx, address, 0, &aperture);

	if (!object)
		return ctx->hsakmt_is_svm_api_supported ?
			HSAKMT_STATUS_SUCCESS :
			HSAKMT_STATUS_MEMORY_NOT_REGISTERED;

	if (aperture == &fmm_ctx->cpuvm_aperture) {
		/* APU system memory */
		uint64_t size = 0;

		size = object->size;
		vm_remove_object(&fmm_ctx->cpuvm_aperture, object);
		pthread_mutex_unlock(&aperture->fmm_mutex);
		munmap(address, size);
	} else {
		pthread_mutex_unlock(&aperture->fmm_mutex);

		if (__fmm_release(ctx, object, aperture))
			return HSAKMT_STATUS_ERROR;
	}

	return HSAKMT_STATUS_SUCCESS;
}

static int fmm_set_memory_policy(HsaKFDContext *ctx,
				 uint32_t gpu_id, int default_policy, int alt_policy,
				 uintptr_t alt_base, uint64_t alt_size,
				 uint32_t misc_process_flags)
{
	struct kfd_ioctl_set_memory_policy_args args = {0};

	args.gpu_id = gpu_id;
	args.default_policy = default_policy;
	args.alternate_policy = alt_policy;
	args.alternate_aperture_base = alt_base;
	args.alternate_aperture_size = alt_size;
	args.misc_process_flag = misc_process_flags;

	return hsakmt_ioctl(ctx->fd, AMDKFD_IOC_SET_MEMORY_POLICY, &args);
}

static uint32_t get_vm_alignment(uint32_t device_id)
{
	int page_size = 0;

	if (device_id >= 0x6920 && device_id <= 0x6939) /* Tonga */
		page_size = TONGA_PAGE_SIZE;
	else if (device_id >= 0x9870 && device_id <= 0x9877) /* Carrizo */
		page_size = TONGA_PAGE_SIZE;

	return MAX(PAGE_SIZE, page_size);
}

static HSAKMT_STATUS get_process_apertures(HsaKFDContext *ctx,
	struct kfd_process_device_apertures *process_apertures,
	uint32_t *num_of_nodes)
{
	struct kfd_ioctl_get_process_apertures_new_args args_new = {0};
	struct kfd_ioctl_get_process_apertures_args args_old;

	args_new.kfd_process_device_apertures_ptr = (uintptr_t)process_apertures;
	args_new.num_of_nodes = *num_of_nodes;
	if (!hsakmt_ioctl(ctx->fd, AMDKFD_IOC_GET_PROCESS_APERTURES_NEW,
		      (void *)&args_new)) {
		*num_of_nodes = args_new.num_of_nodes;
		return HSAKMT_STATUS_SUCCESS;
	}

	/* New IOCTL failed, try the old one in case we're running on
	 * a really old kernel */
	memset(&args_old, 0, sizeof(args_old));

	if (hsakmt_ioctl(ctx->fd, AMDKFD_IOC_GET_PROCESS_APERTURES,
		     (void *)&args_old))
		return HSAKMT_STATUS_ERROR;

	if (args_old.num_of_nodes < *num_of_nodes)
		*num_of_nodes = args_old.num_of_nodes;

	memcpy(process_apertures, args_old.process_apertures,
	       sizeof(*process_apertures) * *num_of_nodes);

	return HSAKMT_STATUS_SUCCESS;
}

int hsakmt_open_drm_render_device(HsaKFDContext *ctx, int minor)
{
	char path[128];
	int index, fd, dev_init_ret;
	uint32_t major_drm, minor_drm;
	struct amdgpu_device **device_handle;
	struct hsa_kfd_fmm_context *fmm_ctx = hsakmt_kfdcontext_get_fmm_context(ctx);

	/* Bypass amdgpu if we're running a model. Return ctx->fd, which is the
	 * backing for all our "GPU" memory. */
	if (hsakmt_use_model)
		return ctx->fd;

	if (minor < DRM_FIRST_RENDER_NODE || minor > DRM_LAST_RENDER_NODE) {
		pr_err("DRM render minor %d out of range [%d, %d]\n", minor,
		       DRM_FIRST_RENDER_NODE, DRM_LAST_RENDER_NODE);
		return -EINVAL;
	}
	index = minor - DRM_FIRST_RENDER_NODE;

	/* If the render node was already opened, keep using the same FD */
	if (fmm_ctx->drm_render_fds[index])
		return fmm_ctx->drm_render_fds[index];

	sprintf(path, "/dev/dri/renderD%d", minor);
	fd = open(path, O_RDWR | O_CLOEXEC);
	if (fd < 0) {
		if (errno != ENOENT && errno != EPERM) {
			pr_err("Failed to open %s: %s\n", path, strerror(errno));
			if (errno == EACCES)
				pr_info("Check user is in \"video\" group\n");
		}
		return -errno;
	}
	fmm_ctx->drm_render_fds[index] = fd;

	/* Phase 1B: Skip amdgpu_device_initialize if topology already did it for primary context */
	if (ctx->hsakmt_is_primary_ctx) {
		extern bool g_topology_drm_init_done[];
		extern bool g_topology_drm_initialized;
		if (g_topology_drm_initialized &&
		    index >= 0 && index < 128 &&
		    g_topology_drm_init_done[index]) {
			pr_debug("Skipping amdgpu_device_initialize for renderD%d (topology already initialized)\n", DRM_FIRST_RENDER_NODE + index);
			dev_init_ret = 0;
			*device_handle = NULL;
		} else {
			dev_init_ret = amdgpu_device_initialize(fd, &major_drm, &minor_drm, device_handle);
		}
	} else if (hsakmt_fn_amdgpu_device_initialize2) {
		dev_init_ret = hsakmt_fn_amdgpu_device_initialize2(fd, false, &major_drm, &minor_drm,
						    (HsaAMDGPUDeviceHandle *)device_handle);
	} else {
		pr_err("Secondary context amdgpu device init failed: libdrm version < 2.4.121\n");
		dev_init_ret = -1;
		*device_handle = 0;
	}

	if (!dev_init_ret) {
		/* if amdgpu_device_get_fd available query render fd that libdrm uses,
		 * then close drm_render_fds above, replace it by fd libdrm uses.
		 */
		if (hsakmt_fn_amdgpu_device_get_fd && *device_handle != NULL) {
			fd = hsakmt_fn_amdgpu_device_get_fd(*device_handle);
			if (fd > 0) {
				close(fmm_ctx->drm_render_fds[index]);
				fmm_ctx->drm_render_fds[index] = fd;
			} else {
				pr_err("amdgpu_device_get_fd failed: %d\n", fd);
				amdgpu_device_deinitialize(*device_handle);
				*device_handle = 0;
			}
		}
	}

	return fd;
}

static HSAKMT_STATUS acquire_vm(HsaKFDContext *ctx, uint32_t gpu_id, int fd)
{
	struct kfd_ioctl_acquire_vm_args args;

	args.gpu_id = gpu_id;
	args.drm_fd = fd;
	pr_info("acquiring VM for %x using %d\n", gpu_id, fd);
	if (hsakmt_ioctl(ctx->fd, AMDKFD_IOC_ACQUIRE_VM, (void *)&args)) {
		pr_err("AMDKFD_IOC_ACQUIRE_VM failed\n");
		return HSAKMT_STATUS_ERROR;
	}

	return HSAKMT_STATUS_SUCCESS;
}
